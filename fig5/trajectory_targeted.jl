using Random
using LinearAlgebra
using SparseArrays
using Arpack
using Statistics
using Plots
using JLD2
using StatsBase


## data data_generaation
function data_generated(na, step_each)
    # step_each = 40
    transient_step_each = 5000
    nt = step_each + transient_step_each
    timesteps = na*nt

    a_list = vcat(
    collect(3.3:0.01:3.45),collect(3.5:0.01:3.57),collect(3.65:0.01:3.69),
)
    a_list_random = sample(a_list, na-1; replace=false)
    a_list_random = [a_list_random;3.95]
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


function data_generated_prediction(a;  predict_length = 100)
    data_list_prediction = zeros(1,predict_length)
    x = 2*rand() - 1
    for t in 1:predict_length
        x = (a - 1) * x - a * x^3
        data_list_prediction[t] = x
    end
    return data_list_prediction
end


## training
function reservoir_computer_training(dim_reservoir, dim_system, W_b_scale, W_in_scale, rho, reservoir_density, beta, data, data_w,  lalpha, bias, na, step_each)

    Random.seed!(47)

    A = zeros(dim_reservoir, dim_reservoir)

    for i in 1:dim_reservoir
    for j in i+1:dim_reservoir

        if rand() < reservoir_density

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
        r_all[:, ti+1] = (1 - lalpha) .* r_all[:, ti] .+ lalpha .* tanh.(A * r_all[:, ti] .+ W_in * data[1, (ni-1)*segment_length+ti] .+ W_b .* (data[2, (ni-1)*segment_length+ti] - bias))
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
    # Wout = weights["W_out"]
    return A, W_in, W_b, Wout, pred_train, rstate0

end


function generated_trajectory(A, W_in, Wout, alpha, rstate0, bias, W_b)
Λ = A + W_in * Wout
α = alpha
N = size(Λ, 1)
rstate_initial = rstate0

bif_params_plot = collect(3.2:0.01:4.2)

timestepss = 3000
broadcast_shape = 3000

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

    x_listfinal[k, :] .= vec(x_list[:, end-broadcast_shape+1:end])
    r_list[:,k] = rstate0
end


pts_bif_rc = [bif_params_plot x_listfinal]

return pts_bif_rc

end





dim_reservoir = 500
dim_system = 1
beta = 5e-4
rho = 0.7525
W_in_scale = 2.1865546126810197
W_b_scale = 0.5
lalpha = 0.2
reservoir_density = 0.6567219688129042
bias = 1.3717423221888612
na_list = [6]
step_list = [40,60,80,100,200,400,600,800,1000,2000,3000,4000,5000,6000]
n_repeat = 50

mkpath("results_trajectory_targeted$dim_reservoir")

params = Tuple{Int, Int}[]

for na in na_list
    for step_each in step_list
        push!(
            params,
            (na, step_each)
        )
    end
end

number_of_jobs = length(params)

array_task_id =
    parse(
        Int,
        ENV["SLURM_ARRAY_TASK_ID"]
    )

job_index = array_task_id + 1

na, step_each = params[job_index]

println(
    "Start Slurm array task: ",
    "task_id=$array_task_id, ",
    "job_index=$job_index, ",
    "na=$na, ",
    "step=$step_each"
)

result_dir =
    "results_trajectory_targeted$dim_reservoir"

mkpath(result_dir)

result_filename =
    joinpath(
        result_dir,
        "na$(na)_step$(step_each).jld2"
    )

if isfile(result_filename)
    println(
        "Skip existing result: ",
        "na=$na, step=$step_each"
    )

    exit(0)
end

trajectory_all = Vector{Matrix{Float64}}(undef, n_repeat)
        for repeat in 1:n_repeat
            Random.seed!(100 + repeat)
            data, data_w, a_list_random, nt = data_generated(na, step_each)
            A, W_in, W_b, Wout, pred_train, rstate0 = reservoir_computer_training(dim_reservoir, dim_system, W_b_scale, W_in_scale, rho, reservoir_density, beta, data, data_w,  lalpha, bias, na, step_each)
            pts_bif_rc = generated_trajectory(A, W_in, Wout, lalpha, rstate0, bias, W_b)
            trajectory_all[repeat] = pts_bif_rc

        end
          
          
        @save result_filename na step_each trajectory_all

        println(
            "Finished: na = ",
            na,
            ", step = ",
            step_each,
        )



