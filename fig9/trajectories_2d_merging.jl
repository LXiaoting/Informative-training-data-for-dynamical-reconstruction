using Random
using LinearAlgebra
using SparseArrays
using Arpack
using Statistics
using JLD2
using StatsBase
using LaTeXStrings
using Measures
using CairoMakie
using OrdinaryDiffEqLowOrderRK
import SciMLBase

## original system
function chua!(du, u, p, t)
    x, y, z = u
    α_chua, β_chua, a, b = p
    f = a * x + b * x^3
    du[1] = α_chua * (y - f)
    du[2] = x - y + z
    du[3] = -β_chua * y
    return nothing
end

function chua_trajectory(u0, α_chua, β_chua, a, b, dt, transient, record_steps)
    tspan = (0.0, (transient + record_steps) * dt)
    save_times = range((transient + 1) * dt, step=dt, length=record_steps)
    prob = ODEProblem(chua!, collect(u0), tspan, (α_chua, β_chua, a, b))
    sol = solve(
        prob, RK4(), dt=0.01, adaptive=false,
        saveat=save_times, save_start = false,
        save_end=true, save_everystep=false, dense=false
    )
    SciMLBase.successful_retcode(sol) || error("Integration failed at α = $α_chua: $(sol.retcode)")
    states = Array(sol)
    all(isfinite, states) || error("Non-finite trajectory at α = $α_chua")
    size(states, 2) == record_steps || error("Unexpected saved trajectory length")
    return states
end

## data data_generation
function data_generated(na, step_each, α_train, β_chua, a, b, dt;
                        transient_step_each=10000, washout=3000)
    
    nt = step_each + transient_step_each
    data_list = zeros(3, step_each, 2*na)

    # Two independent branches at each parameter, as in the cubic-map script.
    u0_list = ((1.7, 0.4, -1.6), (-1.7, -0.4, 1.6))
    for (i, α_chua) in enumerate(α_train)
        for (branch, u0) in enumerate(u0_list)
            states = chua_trajectory(u0, α_chua, β_chua, a, b, dt, transient_step_each, step_each)
            data_list[:, :, 2*(i-1)+branch] = states
        end
    end

    data_x = reshape(data_list, 3, :)
    a_list_random = repeat(collect(α_train), inner=2)
    data_a = reshape(repeat(a_list_random, inner=step_each), 1, :)
    data = [data_x; data_a]

    # r after reading u_t predicts u_(t+1).
    # Discard the first washout updates in every segment.
    keep = vcat([
    collect(
        (ni-1)*step_each + washout + 1 : ni*step_each
    )
    for ni in 1:2*na
]...)

data_w = data[:, keep]
    return data, data_w, a_list_random, nt
end

## training
function reservoir_computer_training(dim_reservoir, dim_system, W_b_scale, W_in_scale, rho, density, beta, data, data_w, alpha, bias, na, step_each; washout=3000)

    Random.seed!(47)
    A = zeros(dim_reservoir, dim_reservoir)
    for i in 1:dim_reservoir
        for j in i+1:dim_reservoir
            if rand() < density
                w = rand()
                A[i,j] = w
                A[j,i] = w
            end
        end
    end
    eig_D = maximum(abs.(eigvals(A)))
    A .= (rho / eig_D) .* A

    Random.seed!(36)
    W_b = W_b_scale .* (2 .* rand(dim_reservoir) .- 1)
    Random.seed!(85)
    W_in = W_in_scale .* (2 .* rand(dim_reservoir, dim_system) .- 1)

    train_length =  2 * na * step_each
    r_all_total = zeros(dim_reservoir, train_length)
    segment_length = step_each
    for ni in 1:2*na
    r_all = zeros(dim_reservoir, segment_length + 1)
    for ti in 1:segment_length
        r_all[:, ti+1] = (1 - alpha) .* r_all[:, ti] .+ alpha .* tanh.(A * r_all[:, ti] .+ W_in * data[1:3, (ni-1)*segment_length+ti] .+ W_b .* (data[4, (ni-1)*segment_length+ti] - bias))
    end
    r_all_total[:,(ni-1)*segment_length+1:ni*segment_length] = r_all[:,1:end-1]
    end

    # washout in reservoir state

    ranges2 = [
        (segment_length*k + 1, segment_length*k + washout)
        for k in 0:(2*na-1)
    ]

    remove_cols2 = Int[]
    for (c,b) in ranges2
        append!(remove_cols2, c:b)
    end

    keep = vcat([
    collect(
        (ni-1)*step_each + washout + 1 : ni*step_each
    )
    for ni in 1:2*na
]...)

r_out = r_all_total[:, keep]

    rstate0 = r_out[:,end]
    r_train = r_out[:,1:end]

    y_train = data_w[1:3, 1:size(r_out,2)]
    
    Wout = (y_train * r_train') / (r_train * r_train' + beta * I)
    pred_train = Wout * r_train
    return A, W_in, W_b, Wout, pred_train, rstate0

end





function rc_trajectory_3d(
    A,
    W_in,
    Wout,
    leaking,
    rstate_initial,
    bias,
    W_b,
    α_target,
    branch;
    total_steps = 50000,
    record_steps = 3500,
    
)

    if branch == 1
        rstate0 = copy(rstate_initial)
    elseif branch == 2
        rstate0 = -copy(rstate_initial)
    else
        error("branch must be 1 or 2")
    end

    r_out0 = copy(rstate0)

    # store x, y, z
    xyz = zeros(3, total_steps)

    for j in 1:total_steps

        r = (1 - leaking) .* rstate0 .+
            leaking .* tanh.(
                A * rstate0 .+
                W_in * (Wout * r_out0) .+
                W_b .* (α_target - bias)
            )

        r_out = copy(r)

        rstate0 = r
        r_out0 = r_out

        u = Wout * r_out   # u = [x,y,z]

        xyz[:, j] .= u
    end

    # keep record_steps 
    xyz_record = xyz[:, end-record_steps+1:end]

    return xyz_record
end
  
function extrema(
    x;
    x_pos_threshold = 1.5,
    x_neg_threshold = -1.5
)

    
    n = length(x)

    # state:
    #   +1 = positive scroll
    #   -1 = negative scroll
    #    0 = not determined yet
    state = zeros(Int, n)

    jump_idx = Int[]
    jump_direction = Tuple{Int, Int}[]

    extrema_idx = Int[]
    extrema_value = Float64[]

    # ========================================================
    # Step 1: determine initial scroll
    # ========================================================

    current_state = 0

    if x[1] >0
            current_state = +1
            state[1] = current_state        

    elseif x[1] <0
            current_state = -1
            state[1] = current_state

    end

    if current_state == 0
        println("current state = 0")
    end

    for i in 2:n
        previous_state = current_state
        if x[i] >= x_pos_threshold
            current_state = +1
            state[i] = current_state
        elseif x[i] <= x_neg_threshold
            current_state = -1
            state[i] = current_state
        else
            current_state = previous_state
            state[i] = current_state
        end
    end



    # ========================================================
    # Step 2: find jump point
    # ========================================================

    for i in 2:n-1
        current_state = state[i]
        previous_state = state[i-1]

        if current_state != previous_state

            push!(jump_idx, i)

            push!(
                jump_direction,
                (previous_state, current_state)
            )
        end

        if state[i] == +1

            if x[i] < x[i-1] &&
               x[i] <= x[i+1]

                push!(extrema_idx, i)
                push!(extrema_value, x[i])
            end


        # Negative scroll: local maximum
        elseif state[i] == -1

            if x[i] > x[i-1] &&
               x[i] >= x[i+1]

                push!(extrema_idx, i)
                push!(extrema_value, x[i])
            end
        end

        
    end


    return jump_idx, extrema_idx, extrema_value
end

dim_reservoir = 300
dim_system = 3
beta = 1e-5
na = 30
rho = 0.1
W_in_scale = 2.097018274451636
W_b_scale =  0.6614933574445541
leaking = 0.05

d = 0.05
bias = 2.6
β_chua = 10.0
a = -0.4#-0.38
b = 0.18
dt = 0.04
T_train = 5000
step_each = round(Int, T_train / dt)
α_pre = 6.97
α_post = 6.98
Random.seed!(147)
α_list = collect(6.6:0.001:7.0)
α_train = sample(α_list, na; replace=false)
data, data_w, a_list_random, nt = data_generated(na, step_each, α_train, β_chua, a, b, dt)
A, W_in, W_b, Wout, pred_train, rstate0 = reservoir_computer_training(dim_reservoir, dim_system, W_b_scale, W_in_scale, rho, d, beta, data, data_w, leaking, bias, na, step_each)
# pts_bif_rc = plot_bifurcation(A, W_in, Wout, leaking, rstate0, bias, W_b, a_list_random)
xyz_pre_branch1 = rc_trajectory_3d(
    A,
    W_in,
    Wout,
    leaking,
    rstate0,
    bias,
    W_b,
    α_pre,1
)
jump_idx, extrema_idx, extrema_value = extrema(xyz_pre_branch1[1,:])
pre_extrema_idx1 = extrema_idx

xyz_pre_branch2 = rc_trajectory_3d(
    A,
    W_in,
    Wout,
    leaking,
    rstate0,
    bias,
    W_b,
    α_pre,2
)
jump_idx, extrema_idx, extrema_value = extrema(xyz_pre_branch2[1,:])
pre_extrema_idx2 = extrema_idx

xyz_post_branch1 = rc_trajectory_3d(
    A,
    W_in,
    Wout,
    leaking,
    rstate0,
    bias,
    W_b,
    α_post,1
)
jump_idx, extrema_idx, extrema_value = extrema(xyz_post_branch1[1,:])
post_extrema_idx1 = extrema_idx

xyz_post_branch2 = rc_trajectory_3d(
    A,
    W_in,
    Wout,
    leaking,
    rstate0,
    bias,
    W_b,
    α_post,2
)
jump_idx, extrema_idx, extrema_value = extrema(xyz_post_branch2[1,:])
post_extrema_idx2 = extrema_idx

fig = Figure(size = (1100, 450))

ax1 = Axis(
    fig[1, 1],
    xlabel = L"x",
    ylabel = L"y",
    xgridvisible = false,
    ygridvisible = false,
    title = "Pre-crisis",
    titlesize = 32,
    xlabelsize = 40,
    ylabelsize = 40,
    xticklabelsize = 25,
    yticklabelsize = 25,
)

ax2 = Axis(
    fig[1, 2],
    xlabel = L"x",
    ylabel = L"y",
    xgridvisible = false,
    ygridvisible = false,
    title = "Post-crisis",
    titlesize = 32,
    xlabelsize = 40,
    ylabelsize = 40,
    xticklabelsize = 25,
    yticklabelsize = 25,
)

lines!(
    ax1,
    xyz_pre_branch1[1, :],   # x
    xyz_pre_branch1[2, :],   # y
    color = "#A6D5E8", ##72B9D8
    linewidth = 1.0,
)
scatter!(
    ax1,
    xyz_pre_branch1[1,pre_extrema_idx1],
    xyz_pre_branch1[2,pre_extrema_idx1],
    color = "#72B9D8"
    )

lines!(
    ax1,
    xyz_pre_branch2[1, :],   # x
    xyz_pre_branch2[2, :],   # y
    color = "#F1C6CB", ##E8A5AC
    linewidth = 1.0,
)
scatter!(
    ax1,
    xyz_pre_branch2[1,pre_extrema_idx2],
    xyz_pre_branch2[2,pre_extrema_idx2],
    color = "#E8A5AC",
    )

lines!(
    ax2,
    xyz_post_branch1[1, :],  # x
    xyz_post_branch1[2, :],  # y
    color = "#A6D5E8",
    linewidth = 1.0,
)
scatter!(
    ax2,
    xyz_post_branch1[1,post_extrema_idx1],
    xyz_post_branch1[2,post_extrema_idx1],
    color = "#72B9D8"
    )

lines!(
    ax2,
    xyz_post_branch2[1, :],  # x
    xyz_post_branch2[2, :],  # y
    color = ("#F1C6CB",1),
    linewidth = 1.0,
)
scatter!(
    ax2,
    xyz_post_branch2[1,post_extrema_idx2],
    xyz_post_branch2[2,post_extrema_idx2],
    color = ("#E8A5AC",1)
    )
linkxaxes!(ax1, ax2)
linkyaxes!(ax1, ax2)

display(fig)

CairoMakie.save("merging_trajectory_xy.png", fig, px_per_unit = 3)

fig2 = Figure(size = (1100, 450))

ax1 = Axis(
    fig2[1, 1],
    xlabel = L"x",
    ylabel = L"z",
    xgridvisible = false,
    ygridvisible = false,
    title = "Pre-crisis",
    titlesize = 32,
    xlabelsize = 40,
    ylabelsize = 40,
    xticklabelsize = 25,
    yticklabelsize = 25,
)

ax2 = Axis(
    fig2[1, 2],
    xlabel = L"x",
    ylabel = L"z",
    xgridvisible = false,
    ygridvisible = false,
    title = "Post-crisis",
    titlesize = 32,
    xlabelsize = 40,
    ylabelsize = 40,
    xticklabelsize = 25,
    yticklabelsize = 25,
)

lines!(
    ax1,
    xyz_pre_branch1[1, :],   # x
    xyz_pre_branch1[3, :],   # y
    color = "#A6D5E8",
    linewidth = 1.0,
)
scatter!(
    ax1,
    xyz_pre_branch1[1,pre_extrema_idx1],
    xyz_pre_branch1[3,pre_extrema_idx1],
    color = "#72B9D8"
    )

lines!(
    ax1,
    xyz_pre_branch2[1, :],   # x
    xyz_pre_branch2[3, :],   # y
    color = "#F1C6CB",
    linewidth = 1.0,
)
scatter!(
    ax1,
    xyz_pre_branch2[1,pre_extrema_idx2],
    xyz_pre_branch2[3,pre_extrema_idx2],
    color = "#E8A5AC"
    )

lines!(
    ax2,
    xyz_post_branch1[1, :],  # x
    xyz_post_branch1[3, :],  # y
    color = "#A6D5E8",
    linewidth = 1.0,
)
scatter!(
    ax2,
    xyz_post_branch1[1,post_extrema_idx1],
    xyz_post_branch1[3,post_extrema_idx1],
    color = "#72B9D8"
    )

lines!(
    ax2,
    xyz_post_branch2[1, :],  # x
    xyz_post_branch2[3, :],  # y
    color = ("#F1C6CB", 1),
    linewidth = 1.0,
)
scatter!(
    ax2,
    xyz_post_branch2[1,post_extrema_idx2],
    xyz_post_branch2[3,post_extrema_idx2],
    color = ("#E8A5AC", 1)
    )
linkxaxes!(ax1, ax2)
linkyaxes!(ax1, ax2)

display(fig2)

CairoMakie.save("merging_trajectory_xz.png", fig2, px_per_unit = 3)