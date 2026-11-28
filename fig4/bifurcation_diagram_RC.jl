using Random
using LinearAlgebra
using SparseArrays
using Arpack
using Statistics
using PyCall
using JLD2
using StatsBase
using LaTeXStrings
using Measures
using CairoMakie


## data data_generation
function data_generated(na, step_each)

    transient_step_each = 5000
    nt = step_each + transient_step_each
    timesteps = na*nt
    a_list = collect(2:0.0001:3.95)

    Random.seed!(1234)

    a_list_random = sample(a_list, na; replace=false)

    data_list = zeros(2*na,nt)
    for (i, a) in enumerate(a_list_random)
            x = 0.5
        for t in 1:nt
            x = (a - 1) * x - a * x^3
            data_list[2i-1,t] = x
        end
            x = -0.5
        for t in 1:nt
            x = (a - 1) * x - a * x^3
            data_list[2i,t] = x
        end
    end

    data_list = data_list[:,transient_step_each+1:end]
    data_x = reshape(permutedims(data_list), 1, :)
    data_list_w = reshape(permutedims(data_list[:,31:end]), 1, :)

    a_list_random = repeat(a_list_random, inner=2)
    data_a = a_list_random .* ones(size(a_list_random,1),step_each)
    data_a_w = reshape(permutedims(data_a[:,31:end]), 1, :)
    data_a = reshape(permutedims(data_a), 1, :)
    
    data = [data_x;data_a]
    data_w = [reshape(permutedims(data_list_w), 1, :);reshape(permutedims(data_a_w), 1, :)]

    return data, data_w, a_list_random, nt
end


## training
function reservoir_computer_training(dim_reservoir, dim_system, W_b_scale, W_in_scale, rho, density, beta, data, data_w,  alpha, bias, na, step_each)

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
    A .= (rho / abs(eig_D)) .* A

   
    Random.seed!(36)
    W_b = W_b_scale.* (2 .* rand(dim_reservoir) .- 1)
   

    # W_in
    Random.seed!(85)
    W_in = W_in_scale .* (2 .* rand(dim_reservoir, dim_system) .- 1)

    

    # training
    train_length =  2 * na * step_each
    r_all_total = zeros(dim_reservoir, train_length)
    segment_length = step_each
    for ni in 1:2*na
    r_all = zeros(dim_reservoir, segment_length + 1)
    for ti in 1:segment_length
        r_all[:, ti+1] = (1 - alpha) .* r_all[:, ti] .+ alpha .* tanh.(A * r_all[:, ti] .+ W_in * data[1, (ni-1)*segment_length+ti] .+ W_b .* (data[2, (ni-1)*segment_length+ti] - bias))
    end
    r_all_total[:,(ni-1)*segment_length+1:ni*segment_length] = r_all[:,1:end-1]
    end

    # washout in reservoir state

    ranges2 = [
        (segment_length*k + 1, segment_length*k + 30)
        for k in 0:(2*na-1)
    ]

    remove_cols2 = Int[]
    for (c,b) in ranges2
        append!(remove_cols2, c:b)
    end

    keep3 =
    setdiff(
        1:size(r_all_total,2),
        remove_cols2
    )

    r_out = r_all_total[:, keep3]


    rstate0 = r_out[:,end]
    r_train = r_out[:,1:end]

    y_train = reshape(data_w[1, 1:size(r_out,2)], 1, :)
    
    Wout = y_train * r_train' * inv(r_train * r_train' + beta * I(dim_reservoir))
    pred_train = Wout * r_train

    return A, W_in, W_b, Wout, pred_train, rstate0

end





## plot bifurcation of RC

using JLD2
function plot_bifurcation(A, W_in, Wout, alpha, rstate0, bias, W_b, a_list_random)
Λ = A + W_in * Wout
α = alpha
N = size(Λ, 1)
rstate_initial = rstate0
# rstate_initial = 2 .* rand(N).-1

# concatenate
bif_params_plot = collect(1.5:0.001:4.3)



timestepss = 600
broadcast_shape = 50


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


rstate0 = rstate_initial
for (k, bif_param) in enumerate(bif_params_plot)
    # copy initial reservoir state
    r_out0 = rstate0
    for j in 1:timestepss

        r = copy(rstate0)
        r_out = copy(r_out0)

        # reservoir update
        r = (1 - α) .* rstate0 .+
            α .* tanh.(
                A * rstate0 .+
                W_in * Wout * r_out .+
                W_b .* (bif_param - bias)
            )
        r_out = copy(r)

        rstate0 = r
        r_out0 = r_out
        x = Wout * r_out
        x_list[:, j] = x
        

    end

    # save last 30 points
    x_listfinal[k, :] .= vec(x_list[:, end-broadcast_shape+1:end])
    r_list[:,k] = rstate0
    
end



x_list2 = zeros(1, timestepss)

x_listfinal2 = zeros(
    length(bif_params_plot),
    broadcast_shape
)


for (k, bif_param) in enumerate(bif_params_plot)
    # copy initial reservoir state
    rstate0 = -copy(r_list[:,k])
    r_out0 = rstate0

    for j in 1:timestepss

        r = copy(rstate0)
        r_out = copy(r_out0)

        # reservoir update
        r = (1 - α) .* rstate0 .+
            α .* tanh.(
                A * rstate0 .+
                W_in * Wout * r_out .+
                W_b .* (bif_param - bias)
            )
        r_out = copy(r)

        rstate0 = r
        r_out0 = r_out
        x = Wout * r_out
        x_list2[:, j] = x

    end

    x_listfinal2[k, :] .= vec(x_list2[:, end-broadcast_shape+1:end])

end

pts_bif_rc = vcat(
    hcat(
        vec(bif_broadcasted),
        vec(x_listfinal)
    ),
    hcat(
        vec(bif_broadcasted),
        vec(x_listfinal2)
    )
)

println(size(pts_bif_rc))


fig =
        Figure(
            size = (1200, 700)
        )
ax =
        Axis(
            fig[1, 1],
            # title = "Bifurcation diagram",
            xlabel = L"a",
            ylabel = "Output projection",
            titlesize = 32,
            xlabelsize = 40,
            ylabelsize = 40,

            xticklabelsize = 25,
            yticklabelsize = 25,

            xgridvisible = false,
            ygridvisible = false,

            xminorticksvisible = true,
            yminorticksvisible = true,
            yticks = [-18,-10,0,10,18],
        )
scatter!(
        ax,
        vec(bif_broadcasted),
        vec(x_listfinal),

        markersize = 1,

        color =
            RGBAf(
                36/255,
                52/255,
                71/255,
                0.60
            )
    )


    scatter!(
        ax,
        vec(bif_broadcasted),
        vec(x_listfinal2),

        markersize = 1,

        color =
            RGBAf(
                36/255,
                52/255,
                71/255,
                0.60
            )
    )
    xlims!(
        ax,
        1.5,
        4.3
    )
ylims!(
        ax,
        -18,
        18
    )
y_marker = min(minimum(x_listfinal), minimum(x_listfinal2))-1
# y_marker = -17

    scatter!(
        ax,
        a_list_random[1:2:end],
        fill(
            y_marker,
            length(a_list_random[1:2:end])
        ),

        marker = :utriangle,

        markersize = 10,

        color = "#B30021"
    )
    vlines!(
    ax, [4.0],
    color = "#17365D",
    linewidth = 4,
    linestyle = :dash
    )
    # ylims!(ax, plot_limits...)
    display(fig)

save("bifurcation_diagram_RC_na$na step$step_each.png", fig, px_per_unit = 3)

return pts_bif_rc
end


function cubic(x, a)
    return (a - 1) * x - a * x^3
end

function F!(F, z, a)

    x = z[1]

    F[1] = cubic(x, a) - x

end

function derivative(x, a)

    return (a - 1) - 3a*x^2

end
# ================================
# plotting
# ================================



dim_reservoir = 400
dim_system = 1
beta = 5e-4
na = 800
rho = 0.7525
W_in_scale = 2.1865546126810197
W_b_scale = 0.5
leaking = 0.2
step_each = 2000
density = 0.6567219688129042
bias = 1.3717423221888612
Random.seed!(147)
data, data_w, a_list_random, nt = data_generated(na, step_each)
A, W_in, W_b, Wout, pred_train, rstate0 = reservoir_computer_training(dim_reservoir, dim_system, W_b_scale, W_in_scale, rho, density, beta, data, data_w, leaking, bias, na, step_each)
pts_bif_rc = plot_bifurcation(A, W_in, Wout, leaking, rstate0, bias, W_b,a_list_random)  
   
filename = "data_prediction na$na step$step_each.jld2"
@save filename na step_each a_list_random pts_bif_rc A W_in W_b Wout pred_train rstate0 dim_reservoir dim_system beta rho leaking density bias


