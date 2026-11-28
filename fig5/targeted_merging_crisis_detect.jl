using JLD2
using Statistics

function merging_fraction(trajectory)

    n_pos = count(x -> x > 0, trajectory)
    n_neg = count(x -> x < 0, trajectory)

    fraction_opposite =
        min(n_pos, n_neg) / length(trajectory)

    return fraction_opposite
end


function detect_merging_crisis_true(pts_bif_rc)
    a_list = pts_bif_rc[:,1]        
    N_a = length(a_list)
    threshold = 0.01
    for i in 1:N_a
        a = pts_bif_rc[i, 1]
        trajectory = vec(pts_bif_rc[i, 2:end])
        fraction_opposite = merging_fraction(trajectory)
        
        if fraction_opposite >= threshold

            return (
                crisis_point = a,
                crisis_idx = i,
                trajectory = trajectory
            )
        end

    end


    return (
        crisis_point = nothing,
        crisis_idx = nothing
    )
end

dim_reservoir = 200
na_list = [6]
step_list = [40,60,80,100,200,400,600,800,1000,2000,3000,4000,5000,6000]

true_crisis = 3.598


result_dir = "results_trajectory_targeted$dim_reservoir"
save_dir = joinpath(result_dir, "merging_crisis_results")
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
                a -> 3.4 - 1e-8 <= a <= 3.8 + 1e-8,
                data_prediction1000[:, 1]
            )

            pts_bif_rc = data_prediction1000[selected_rows, :]

            result = detect_merging_crisis_true(pts_bif_rc)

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