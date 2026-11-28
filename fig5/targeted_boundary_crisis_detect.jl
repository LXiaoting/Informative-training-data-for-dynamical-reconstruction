using JLD2
using Statistics

dim_reservoir = 200
na_list = [6]
step_list = [40,60,80,100,200,400,600,800,1000,2000,3000,4000,5000,6000]

result_dir = "results_trajectory_targeted$dim_reservoir"
save_dir = joinpath(result_dir, "boundary_crisis_results")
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

        value_threshold = 4.0
        jump_threshold = 3.0

        for repeat in 1:n_repeat

            data_prediction = trajectory_all[repeat]

            selected_rows = findall(
                a -> 3.8 - 1e-8 <= a <= 4.2 + 1e-8,
                data_prediction[:, 1]
            )


            a_crisis_list = data_prediction[selected_rows, 1]

            crisis_index = nothing

            for (i, a) in enumerate(a_crisis_list)

                prediction = vec(
                    data_prediction[selected_rows[i], 2:end]
                )

                transition_index = nothing

                if !isfinite(prediction[1])
                    transition_index = 1
                else
                    for t in 2:length(prediction)

                        x_prev = prediction[t - 1]
                        x_now = prediction[t]

                        if !isfinite(x_now)
                            transition_index = t
                            break
                        end

                        is_jump = isfinite(x_prev) &&
                                  abs(x_now) > value_threshold &&
                                  abs(x_now - x_prev) > jump_threshold

                        if is_jump
                            transition_index = t
                            break
                        end
                    end
                end

                if crisis_index === nothing &&
                   transition_index !== nothing

                    crisis_index = i
                end
            end

            if crisis_index === nothing

                crisis_point[repeat] = NaN
                crisis_distance[repeat] = 0.2

            else

                crisis_detected[repeat] = true
                crisis_point[repeat] = a_crisis_list[crisis_index]

                crisis_distance[repeat] = round(
                    abs(crisis_point[repeat] - 4.0);
                    digits = 12
                )
            end
        end

        crisis_distance_mean = mean(crisis_distance)

        crisis_distance_std = n_repeat > 1 ?
            std(crisis_distance) : NaN

        valid_data = crisis_distance_mean < 0.1

        result_filename = joinpath(
            save_dir,
            "na$(na)_step$(step_each).jld2"
        )

        @save result_filename na step_each dim_reservoir n_repeat crisis_point crisis_distance crisis_detected crisis_distance_mean crisis_distance_std valid_data

        println(
            "Finished: na = ", na,
            ", step = ", step_each,
            ", mean error = ", crisis_distance_mean,
            ", valid = ", valid_data
        )
    end
end