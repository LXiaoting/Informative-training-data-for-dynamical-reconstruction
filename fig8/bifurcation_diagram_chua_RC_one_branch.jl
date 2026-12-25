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
        save_end=true, save_everystep=false, dense=false, maxiters = 2_000_000
    )
    SciMLBase.successful_retcode(sol) || error("Integration failed at α = $α_chua: $(sol.retcode)")
    states = Array(sol)
    all(isfinite, states) || error("Non-finite trajectory at α = $α_chua")
    size(states, 2) == record_steps || error("Unexpected saved trajectory length")
    return states
end

## data data_generation
function data_generated(na, step_each, α_train, β_chua, a, b, dt;
                        transient_step_each=5000, washout=500)
    
    nt = step_each + transient_step_each
    data_list = zeros(3, step_each, na)

    u0 = (1.7, 0.4, -1.6)
    for (i, α_chua) in enumerate(α_train)
        states = chua_trajectory(u0, α_chua, β_chua, a, b, dt, transient_step_each, step_each)
        data_list[:, :, i] = states
    end

    data_x = reshape(data_list, 3, :)
    a_list_random = collect(α_train)
    data_a = reshape(repeat(a_list_random, inner=step_each), 1, :)
    data = [data_x; data_a]

    # r after reading u_t predicts u_(t+1).
    # Discard the first washout updates in every segment.
    keep = vcat([
    collect(
        (ni-1)*step_each + washout + 1 : ni*step_each
    )
    for ni in 1:na
]...)

data_w = data[:, keep]
    return data, data_w, a_list_random, nt
end

## training
function reservoir_computer_training(dim_reservoir, dim_system, W_b_scale, W_in_scale, rho, density, beta, data, data_w, alpha, bias, na, step_each; washout=500)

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

    train_length =  na * step_each
    r_all_total = zeros(dim_reservoir, train_length)
    segment_length = step_each
    for ni in 1:na
    r_all = zeros(dim_reservoir, segment_length + 1)
    for ti in 1:segment_length
        r_all[:, ti+1] = (1 - alpha) .* r_all[:, ti] .+ alpha .* tanh.(A * r_all[:, ti] .+ W_in * data[1:3, (ni-1)*segment_length+ti] .+ W_b .* (data[4, (ni-1)*segment_length+ti] - bias))
    end
    r_all_total[:,(ni-1)*segment_length+1:ni*segment_length] = r_all[:,1:end-1]
    end

    # washout in reservoir state

    ranges2 = [
        (segment_length*k + 1, segment_length*k + washout)
        for k in 0:(na-1)
    ]

    remove_cols2 = Int[]
    for (c,b) in ranges2
        append!(remove_cols2, c:b)
    end

    keep = vcat([
    collect(
        (ni-1)*step_each + washout + 1 : ni*step_each
    )
    for ni in 1:na
]...)

r_out = r_all_total[:, keep]

    rstate0 = r_out[:,end]
    r_train = r_out[:,1:end]

    y_train = data_w[1:3, 1:size(r_out,2)]
    
    Wout = y_train * r_train' * inv(r_train * r_train' + beta * I(dim_reservoir))
    pred_train = Wout * r_train

    return A, W_in, W_b, Wout, pred_train, rstate0

end


function reservoir_state_from_training(A, W_in, W_b, alpha, bias,
                                       data, a_list_random, step_each,
                                       parameter, branch)
    
    segments = findall(p -> isapprox(p, parameter; atol=1e-12, rtol=0), a_list_random)
   
    offset = (segments[branch] - 1) * step_each
    r = zeros(size(A, 1))
    
    for ti in 1:(step_each - 1)
        idx = offset + ti
        r = (1 - alpha) .* r .+ alpha .* tanh.(
            A * r .+ W_in * data[1:3, idx] .+ W_b .* (data[4, idx] - bias)
        )
    end
    return r
end


## plot bifurcation of RC
function plot_bifurcation(A, W_in, Wout, alpha, rstate01,rstate02, bias, W_b, a_list_random)
Λ = A + W_in * Wout
α = alpha
N = size(Λ, 1)
# rstate_initial = rstate0

# concatenate
bif_params_plot = collect(6.6:0.001:7.0)

timestepss = 50000
broadcast_shape = 5000

bif_repeated = repeat(bif_params_plot, inner=broadcast_shape)

bif_broadcasted = reshape(
    bif_repeated,
    broadcast_shape,
    length(bif_params_plot)
)'


x_list = zeros(1, timestepss)

x_listfinal = zeros(
    length(bif_params_plot),
    broadcast_shape
)

r_list = zeros(N,length(bif_params_plot))
α_plot = Float64[]
x_plot = Float64[]
rstate0 = rstate01
for (k, bif_param) in enumerate(bif_params_plot)
    
    r_out0 = rstate0
    for j in 1:timestepss

        r = copy(rstate0)
        r_out = copy(r_out0)

        # reservoir update
        r = (1 - α) .* rstate0 .+
            α .* tanh.(
                A * rstate0 .+
                W_in * (Wout * r_out) .+
                W_b .* (bif_param - bias)
            )
        r_out = copy(r)

        rstate0 = r
        r_out0 = r_out
        u = Wout * r_out
        x_list[1, j] = u[1]
        

    end

    x_listfinal[k, :] .= vec(x_list[:, end-broadcast_shape+1:end])
    r_list[:,k] = rstate0

    if maximum(x_listfinal[k,:]) - minimum(x_listfinal[k,:]) < 1.0e-7
        push!(α_plot, bif_param)
        push!(x_plot, x_listfinal[k,end])
    else
        jump_idx, extrema_idx, extrema_value = extrema(x_listfinal[k,:])
        append!(α_plot, fill(bif_param, length(extrema_value)))
        append!(x_plot, extrema_value)
    end
end


x_list2 = zeros(1, timestepss)

x_listfinal2 = zeros(
    length(bif_params_plot),
    broadcast_shape
)

# rstate0 = rstate02
for (k, bif_param) in enumerate(bif_params_plot)
    rstate0 = -copy(r_list[:,k])
    r_out0 = rstate0
    for j in 1:timestepss

        r = copy(rstate0)
        r_out = copy(r_out0)

        # reservoir update
        r = (1 - α) .* rstate0 .+
            α .* tanh.(
                A * rstate0 .+
                W_in * (Wout * r_out) .+
                W_b .* (bif_param - bias)
            )
        r_out = copy(r)

        rstate0 = r
        r_out0 = r_out
        u = Wout * r_out
        x_list2[1, j] = u[1]
        

    end

    x_listfinal2[k, :] .= vec(x_list2[:, end-broadcast_shape+1:end])


    if maximum(x_listfinal2[k,:]) - minimum(x_listfinal2[k,:]) < 1.0e-7
        push!(α_plot, bif_param)
        push!(x_plot, x_listfinal2[k,end])
    else
        jump_idx, extrema_idx, extrema_value = extrema(x_listfinal2[k,:])
        append!(α_plot, fill(bif_param, length(extrema_value)))
        append!(x_plot, extrema_value)
    end
end



pts_bif_rc = hcat(α_plot, x_plot)

println(size(pts_bif_rc))




return pts_bif_rc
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
na = 60
rho = 0.1
W_in_scale = 2.097018274451636
W_b_scale =  0.6614933574445541
leaking = 0.05
T_train = 5000
d = 0.05
bias = 2.6
β_chua = 10.0
a = -0.4#-0.38
b = 0.18
dt = 0.08                    # each RC step predicts dt time units
step_each = round(Int, T_train / dt)
run_id = parse(
    Int,
    ENV["SLURM_ARRAY_TASK_ID"]
)

println("============================================")
println("Starting run $run_id")
println("SLURM job ID: ", get(ENV, "SLURM_JOB_ID", "unknown"))
println("============================================")



result_dir = "results_one_branch"
mkpath(result_dir)
Random.seed!(100+run_id)
# α_train = [6.7; 6.8;6.85;6.9;6.95;6.96; 6.975;6.98;6.985; 6.99]
# α_train = [7.85; 8.02; 8.032]
α_list = collect(6.6:0.0001:7.0)
α_train = sample(α_list, na; replace=false)
na = length(α_train)
data, data_w, a_list_random, nt = data_generated(na, step_each,
        α_train, β_chua, a, b, dt)
        
A, W_in, W_b, Wout, pred_train, rstate0 = reservoir_computer_training(
        dim_reservoir, dim_system, W_b_scale, W_in_scale, rho, d,
        beta, data, data_w, leaking, bias, na, step_each)
parameter=α_train[1]
branch1 = 1
rstate01 = reservoir_state_from_training(
    A, W_in, W_b, leaking, bias, data, a_list_random, step_each, parameter, branch1)
rstate02 = -rstate01
pts_bif_rc = plot_bifurcation(A, W_in, Wout, leaking, rstate01, rstate02, bias, W_b, a_list_random)  


# ================================
# plotting
# ================================

fig =
        Figure(
            size = (800, 500)
        )


    ax =
        Axis(
            fig[1, 1],
            title = "Reconstruction with single-branch training",
            xlabel = L"\alpha",
            ylabel = "Output projection",
            titlesize = 32,
            xlabelsize = 40,
            ylabelsize = 40,

            xticklabelsize = 25,
            yticklabelsize = 25,

            xgridvisible = false,
            ygridvisible = false,

            xminorticksvisible = true,
            yminorticksvisible = true
        )

scatter!(
        ax,
        pts_bif_rc[:,1],
        pts_bif_rc[:,2],

        markersize = 1.2,

        color =
            RGBAf(
                36/255,
                52/255,
                71/255,
                0.90
            )
    )


y_marker =
        -1.25


    scatter!(
        ax,
        a_list_random,
        fill(
            y_marker,
            length(a_list_random[1:end])
        ),

        marker = :utriangle,

        markersize = 25,

        color = "#B30021"
    )
    display(fig)




output_file = joinpath(
    result_dir,
    "run_$(lpad(run_id, 2, '0')).png"
)

save(output_file,fig,px_per_unit = 3)