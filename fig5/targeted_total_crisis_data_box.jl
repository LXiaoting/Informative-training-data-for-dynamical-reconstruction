using JLD2
using Statistics
using CairoMakie
using LaTeXStrings


N_list = [200, 300, 400, 500]

na = 6

step_list = [
    200, 400,
    600, 800, 1000, 2000, 3000, 4000, 5000, 6000
]

Nt_list = step_list .* 2



output_dir = "results_targeted_total_error"
mkpath(output_dir)

total_error_mean = fill(
    NaN,
    length(N_list),
    length(step_list)
)

total_error_std = fill(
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
        boundary_error = vec(boundary_result["crisis_distance"])

        n_repeat = length(boundary_error)

        @assert n_repeat > 0 "Boundary 误差数组为空"
        @assert all(isfinite, boundary_error) "Boundary 误差包含非有限值"

        if haskey(boundary_result, "valid_data")
            valid_data = boundary_result["valid_data"]
        else
            valid_data = mean(boundary_error) < 0.2
        end

        @assert valid_data isa Bool "valid_data 应为整组数据的 Bool 标记"

        if !valid_data

            total_error_all[j, i] = fill(2.0, n_repeat)
            total_error_mean[j, i] = 2.0
            total_error_std[j, i] = n_repeat > 1 ? 0.0 : NaN

            println(
                "N=$N, step=$step_each",
                ", invalid boundary: total error = 2.0"
            )

            continue
        end

        if !isfile(interior_filename) || !isfile(merging_filename)
            println(
                "Missing interior/merging file: ",
                "N=$N, step=$step_each"
            )
            continue
        end

        interior_error = vec(
            load(interior_filename, "crisis_distance")
        )

        merging_error = vec(
            load(merging_filename, "crisis_distance")
        )

        @assert length(interior_error) == length(merging_error) == n_repeat "三类误差的重复次数不一致"

        @assert all(isfinite, interior_error) "Interior 误差包含非有限值"
        @assert all(isfinite, merging_error) "Merging 误差包含非有限值"


        total_error =
            interior_error .+ merging_error .+ boundary_error

        total_error_all[j, i] = total_error
        total_error_mean[j, i] = mean(total_error)


        total_error_std[j, i] = n_repeat > 1 ?
            std(total_error) : NaN

        valid_data_all[j, i] = true

        println(
            "N=$N, step=$step_each",
            ", mean=$(total_error_mean[j, i])",
            ", std=$(total_error_std[j, i])"
        )
    end
end





# box_color = "#DED4ED"
# edge_color = "#8870AD"
# mean_color = "#624A80"

all_errors = [
    e
    for errors in total_error_all
    for e in errors
    if isfinite(e)
]



y_upper = 0.62

for (j, N) in enumerate(N_list)
    mean_values = total_error_mean[j, :]
    mean_idx = findall(isfinite, mean_values)

    first_idx = findfirst(
        μ -> isfinite(μ) && μ < 0.1,
        mean_values
    )

    group_errors = [
        filter(isfinite, total_error_all[j, i])
        for i in eachindex(step_list)
    ]

    if all(isempty, group_errors)
        println("No data to plot: N=$N")
        continue
    end

    fig = Figure(size = (800, 650))

    ax = Axis(
        fig[1, 1],
        title = L"N = %$N",
        titlesize = 50,
        xlabel = L"N_t",
        ylabel = "Total error",
        xticks = (
            1:length(step_list),
            string.(Nt_list)
        ),
        yticks = 0.0:0.1:0.6,
        xlabelsize = 50,
        ylabelsize = 50,
        xticklabelsize = 35,
        yticklabelsize = 35,
        xticklabelrotation = pi / 6,
        xgridvisible = false,
        ygridvisible = false
    )

for i in eachindex(mean_values)

    is_minimum = first_idx !== nothing && i == first_idx

    box_color = is_minimum ? "#F4DEC7" : "#DED4ED"
    edge_color = is_minimum ? "#C47A32" : "#8870AD"
    mean_color = is_minimum ? "#C47A32" : "#624A80"

    errors = group_errors[i]

    isempty(errors) && continue

    CairoMakie.boxplot!(
        ax,
        fill(i, length(errors)),
        errors;
        width = 0.6,
        color = box_color,
        strokecolor = edge_color,
        strokewidth = 1.5,
        show_median = false,
        whiskercolor = edge_color,
        whiskerlinewidth = 1.5,
        whiskerwidth = 0.5,
        show_outliers = true,
        outliercolor = edge_color,
        markersize = 5
    )
end

   
    CairoMakie.hlines!(
        ax,
        [0.1];
        color = :gray,
        linestyle = :dash,
        linewidth = 2
    )

    

    mean_colors = [
        first_idx !== nothing && i == first_idx ?
            "#C47A32" : "#624A80"
        for i in mean_idx
    ]

    CairoMakie.scatter!(
        ax,
        mean_idx,
        mean_values[mean_idx];
        marker = :circle,
        markersize = 20,
        color = mean_colors
    )

    xlims!(ax, 0.4, length(step_list) + 0.6)
    ylims!(ax, -0.05, y_upper)

    display(fig)

    filename_base = "total_error_boxplot_N$(N)_na$(na)"
    CairoMakie.save(
        joinpath(output_dir, filename_base * ".png"),
        fig;
        px_per_unit = 3
    )

    CairoMakie.save(
        joinpath(output_dir, filename_base * ".pdf"),
        fig
    )
end



result_filename = joinpath(
    output_dir,
    "total_error_four_N_na$(na).jld2"
)

@save result_filename N_list na step_list Nt_list valid_data_all total_error_all total_error_mean total_error_std