using JLD2
using Statistics
using CairoMakie
using LaTeXStrings



N_list = [200]


na = 6

step_list = [
    40, 60, 80, 100, 200, 400,
    600, 800, 1000, 2000, 3000, 4000
]

Nt_list = step_list .* 2

colors = [
    "#7F69A8",
    "#72B9D8",
    "#DF8A72",
    "#A7B98C"
]

output_dir = "results_targeted_total_error"
mkpath(output_dir)

total_error_mean = fill(
    NaN,
    length(N_list),
    length(step_list)
)

valid_data_all = falses(
    length(N_list),
    length(step_list)
)


total_error_all = [
    Float64[]
    for j in 1:length(N_list), i in 1:length(step_list)
]

# ===================== 读取与计算 =====================

for (j, N) in enumerate(N_list)

    result_dir = "results_trajectory_targeted$(N)"


    boundary_dir = joinpath(result_dir, "boundary_crisis_results")
    interior_dir = joinpath(result_dir, "interior_crisis_results")
    merging_dir = joinpath(result_dir, "merging_crisis_results")

    for (i, step_each) in enumerate(step_list)

        filename = "na$(na)_step$(step_each).jld2"

        boundary_filename = joinpath(boundary_dir, filename)
        interior_filename = joinpath(interior_dir, filename)
        merging_filename = joinpath(merging_dir, filename)

        if !isfile(boundary_filename)
            println("Missing file: ", boundary_filename)
            continue
        end

        boundary_result = load(boundary_filename)


        if haskey(boundary_result, "valid_data")
            valid_data = boundary_result["valid_data"]
        else
            valid_data =
                mean(boundary_result["crisis_distance"]) < 0.2
        end


        if !valid_data

            n_repeat = length(boundary_result["crisis_distance"])

            total_error_all[j, i] = fill(2.0, n_repeat)
            total_error_mean[j, i] = 2.0
            valid_data_all[j, i] = false

            println(
                "N=$N, step=$step_each",
                ", Nt=$(Nt_list[i])",
                ", invalid boundary: total error = 2.0"
            )

            continue
        end

        if !isfile(interior_filename) || !isfile(merging_filename)
            println("Missing interior/merging file: N=$N, step=$step_each")
            continue
        end

        interior_error = vec(
            load(interior_filename, "crisis_distance")
        )

        merging_error = vec(
            load(merging_filename, "crisis_distance")
        )

        boundary_error = vec(
            load(boundary_filename, "crisis_distance")
        )

        total_error = interior_error .+ merging_error .+boundary_error

        total_error_all[j, i] = total_error
        total_error_mean[j, i] = mean(total_error)
        valid_data_all[j, i] = true

        println(
            "N=$N, step=$step_each",
            ", Nt=$(Nt_list[i])",
            ", total mean error=$(total_error_mean[j, i])"
        )
    end
end



fig = Figure(size = (800, 650))

ax = Axis(
    fig[1, 1],
    xlabel = L"N_t",
    ylabel = "Total error",
    xticks = (1:length(step_list), string.(Nt_list)),
    xlabelsize = 50,
    ylabelsize = 50,
    xticklabelsize = 20,
    yticklabelsize = 20,
    xticklabelrotation = pi / 6,
    xgridvisible = false,
    ygridvisible = false
)

for (j, N) in enumerate(N_list)

    lines!(
        ax,
        1:length(step_list),
        total_error_mean[j, :],
        color = colors[j],
        linewidth = 3,
        label = "N = $N"
    )

    scatter!(
        ax,
        1:length(step_list),
        total_error_mean[j, :],
        color = colors[j],
        markersize = 10
    )
end

axislegend(
    ax,
    position = :rt,
    labelsize = 20,
    framevisible = false
)
hlines!(ax, [0.1], color = :gray, linestyle = :dash, linewidth = 2)
hlines!(ax, [0.2], color = :gray, linestyle = :dash, linewidth = 2)
xlims!(ax, 0.7, length(step_list) + 0.3)

display(fig)

save(
    joinpath(output_dir, "total_error_200.png"),
    fig,
    px_per_unit = 3
)


result_filename = joinpath(
    output_dir,
    "total_error_200.jld2"
)

@save result_filename N_list na step_list Nt_list valid_data_all total_error_all total_error_mean