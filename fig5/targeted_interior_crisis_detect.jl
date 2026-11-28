using JLD2
using Statistics
using Random
using LinearAlgebra
using StatsBase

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

    # for i in 2:2:size(r_out,1)
    #     r_out[i, :] .= r_out[i, :].^2 # even rows square
    # end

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

bif_params_plot = collect(3.27:0.01:3.67)

# ================================
# basic settings
# ================================

timestepss = 3000
broadcast_shape = 1000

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


pts_bif_rc = [bif_params_plot x_listfinal]

return pts_bif_rc

end

function find_three_band(x_ref)
    buffer_fraction = 0.05
    xs = sort(x_ref)

    # distance between neighbouring sorted points
    dx = diff(xs)
    order = sortperm(dx; rev=true)
    d1 = dx[order[1]]
    d2 = dx[order[2]]
    d3 = dx[order[3]]
    # --------------------------------------------
    # Check whether there are really TWO
    # exceptionally large gaps
    # --------------------------------------------
    gap_ratio = d2 / d3

    if gap_ratio < 5
        return nothing
    end

    gap_indices = sort(order[1:2])

    i1 = gap_indices[1]
    i2 = gap_indices[2]

    # three occupied bands
    bands = [
        (xs[1],     xs[i1]),
        (xs[i1+1], xs[i2]),
        (xs[i2+1], xs[end])
    ]

    # original gaps
    raw_gaps = [
        (xs[i1], xs[i1+1]),
        (xs[i2], xs[i2+1])
    ]

    gap_cores = Tuple{Float64, Float64}[]

    for (left, right) in raw_gaps

        width = right - left
        buffer = buffer_fraction * width

        push!(
            gap_cores,
            (
                left + buffer,
                right - buffer
            )
        )
    end

    return bands, raw_gaps, gap_cores, gap_ratio
end

function inside_gap(x, raw_gaps)

    for (left, right) in raw_gaps
        if left < x < right
            return true
        end
    end

    return false
end

function gap_occupancy(trajectory, raw_gaps)

    n_gap = count(x -> inside_gap(x, raw_gaps), trajectory)

    fraction_gap = n_gap / length(trajectory)

    return n_gap, fraction_gap
end

function detect_interior_crisis(pts_bif_rc)
    a_list = pts_bif_rc[:,1]        
    N_a = length(a_list)
    gap_fractions = zeros(N_a)
    candidate = falses(N_a)
    three_band = falses(N_a)

    for i in 1:N_a-1

        trajectory_old = pts_bif_rc[i,2:end]
        trajectory_new = pts_bif_rc[i+1,2:end]
        result = find_three_band(trajectory_old)
        if result === nothing
            continue
        end
        bands, raw_gaps, gap_cores, gap_ratio = result
        three_band[i] = true
        n_gap, fraction_gap = gap_occupancy(trajectory_new, gap_cores)
        gap_fractions[i+1] = fraction_gap
        if fraction_gap >= 0.01

            crisis_point = a_list[i+1]

            return (
                crisis_point = crisis_point,
                crisis_idx = i + 1,
                previous_a = a_list[i],
                gap_fraction = fraction_gap,
                n_gap = n_gap,
                bands = bands,
                raw_gaps = raw_gaps,
                gap_cores = gap_cores,
                gap_ratio = gap_ratio,
                gap_fractions = gap_fractions,
                three_band = three_band
            )
        end

    end
    return (
        crisis_point = nothing,
        crisis_idx = nothing,
        gap_fractions = gap_fractions,
        three_band = three_band
    )


end

dim_reservoir = 200
na_list = [6]
step_list = [40,60,80,100,200,400,600,800,1000,2000,3000,4000,5000,6000]
true_crisis = 3.473
dim_system = 1
beta = 5e-4
rho = 0.7525
W_in_scale = 2.1865546126810197
W_b_scale = 0.5
leaking = 0.2
reservoir_density = 0.6567219688129042
bias = 1.3717423221888612


result_dir = "results_trajectory_targeted$dim_reservoir"
save_dir = joinpath(result_dir, "interior_crisis_results")
mkpath(save_dir)

for na in na_list
    for step_each in step_list

        filename = joinpath(
            result_dir,
            "na$(na)_step$(step_each).jld2"
        )

        if !isfile(filename)
            println("Missing file: ", filename)
            continue
        end

        trajectory_all = load(filename, "trajectory_all")
        n_repeat = length(trajectory_all)

        crisis_point = fill(NaN, n_repeat)
        crisis_distance = fill(NaN, n_repeat)
        crisis_detected = falses(n_repeat)

        for repeat in 1:n_repeat

            data_prediction = trajectory_all[repeat]

            data_prediction1000 = hcat(
                data_prediction[:, 1],
                data_prediction[:, end-999:end]
            )
            selected_rows = findall(
                a -> 3.27 - 1e-8 <= a <= 3.67 + 1e-8,
                data_prediction1000[:, 1]
            )

            pts_bif_rc = data_prediction1000[selected_rows, :]

            result = detect_interior_crisis(pts_bif_rc)
            if result.crisis_point === nothing
                Random.seed!(100 + repeat)
                data, data_w, a_list_random, nt = data_generated(na, step_each)
                A, W_in, W_b, Wout, pred_train, rstate0 = reservoir_computer_training(dim_reservoir, dim_system, W_b_scale, W_in_scale, rho, reservoir_density, beta, data, data_w,  leaking, bias, na, step_each)

                pts_bif_rc = generated_trajectory(A, W_in, Wout, leaking, -rstate0, bias, W_b)
                result = detect_interior_crisis(pts_bif_rc)    
        
            end

            if result.crisis_idx === nothing

                crisis_point[repeat] = NaN
                crisis_distance[repeat] = 1.0

            else

                crisis_detected[repeat] = true
                crisis_point[repeat] = result.crisis_point

                crisis_distance[repeat] = round(
                    abs(crisis_point[repeat] - true_crisis);
                    digits = 12
                )
            end
        end

        crisis_distance_mean = mean(crisis_distance)

        crisis_distance_std = n_repeat > 1 ?
            std(crisis_distance) : NaN

       

        result_filename = joinpath(
            save_dir,
            "na$(na)_step$(step_each).jld2"
        )

        @save result_filename na step_each dim_reservoir n_repeat true_crisis crisis_point crisis_distance crisis_detected crisis_distance_mean crisis_distance_std

        println(
            "Finished: na = ", na,
            ", step = ", step_each,
            ", mean error = ", crisis_distance_mean
        )
    end
end