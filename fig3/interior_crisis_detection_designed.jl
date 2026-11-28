using Random
using LinearAlgebra
using SparseArrays
using Arpack
using Statistics
using Plots
using JLD2
using StatsBase

function generated_trajectory(A, W_in, Wout, alpha, rstate0, bias, W_b)
Λ = A + W_in * Wout
α = alpha
N = size(Λ, 1)
rstate_initial = rstate0

bif_params_plot = collect(3.4:0.001:3.6)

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

function plot_crisis_histograms(pts_bif_rc, result)

    nbins = 100

    if result.crisis_idx === nothing
        error("No crisis point detected, cannot plot histograms.")
    end

    crisis_idx = result.crisis_idx
    prev_idx = crisis_idx - 1

    if prev_idx < 1
        error("crisis_idx is too small; no previous point exists.")
    end

    a_prev = pts_bif_rc[prev_idx, 1]
    a_crisis = pts_bif_rc[crisis_idx, 1]

    x_prev = vec(pts_bif_rc[prev_idx, 2:end])
    x_crisis = vec(pts_bif_rc[crisis_idx, 2:end])

    xmin = min(minimum(x_prev), minimum(x_crisis))
    xmax = max(maximum(x_prev), maximum(x_crisis))

    edges = range(
        xmin,
        xmax;
        length = nbins + 1
    )

    result_prev = find_three_band(x_prev)

    if result_prev === nothing
        error("The previous point is not identified as 3-band chaos.")
    end

    bands, raw_gaps, gap_cores, gap_ratio = result_prev

    # ==================================================
    # Figure layout
    # ==================================================

    fig = Figure(size = (2200, 450))

    # First column: crisis label
    Label(
    fig[1, 1],
    "Interior",
    fontsize = 32,
    rotation = pi/2,
    halign = :center,
    valign = :center,
    tellwidth = false,
    tellheight = false
)
    # ==================================================
    # Axis 1: Pre-crisis histogram
    # ==================================================

    ax1 = Axis(
        fig[1, 2],
        xlabel = L"x",
        ylabel = L"\rho",
        title = "Pre-crisis",
        xgridvisible = false,
        ygridvisible = false,
        titlesize = 32,
        xlabelsize = 40,
        ylabelsize = 40,
        xticklabelsize = 25,
        yticklabelsize = 25
    )

    # ==================================================
    # Axis 2: Post-crisis histogram
    # ==================================================

    ax2 = Axis(
        fig[1, 3],
        xlabel = L"x",
        title = "Post-crisis",
        xgridvisible = false,
        ygridvisible = false,
        titlesize = 32,
        xlabelsize = 40,
        ylabelsize = 40,
        xticklabelsize = 25,
        yticklabelsize = 25
    )

    # ==================================================
    # Axis 3: Pre-crisis time series
    # ==================================================

    ax3 = Axis(
        fig[1, 4],
        xlabel = "time",
        ylabel = L"x",
        title = "Pre-crisis",
        xgridvisible = false,
        ygridvisible = false,
        titlesize = 32,
        xlabelsize = 40,
        ylabelsize = 40,
        xticklabelsize = 25,
        yticklabelsize = 25
    )

    # ==================================================
    # Axis 4: Post-crisis time series
    # ==================================================

    ax4 = Axis(
        fig[1, 5],
        xlabel = "time",
        title = "Post-crisis",
        xgridvisible = false,
        ygridvisible = false,
        titlesize = 32,
        xlabelsize = 40,
        ylabelsize = 40,
        xticklabelsize = 25,
        yticklabelsize = 25
    )

    # ==================================================
    # Histograms
    # ==================================================

    hist!(
        ax1,
        x_prev;
        bins = edges,
        normalization = :pdf,
        color = "#F3D994"
    )

    hist!(
        ax2,
        x_crisis;
        bins = edges,
        normalization = :pdf,
        color = "#F3D994"
    )

    # Shared axes
    linkxaxes!(ax1, ax2)
    linkyaxes!(ax1, ax2)

    # Hide y-axis of ax2
    hideydecorations!(ax2; grid = false)

    # ==================================================
    # Time series
    # ==================================================

    lines!(
        ax3,
        x_prev[150:250];
        color = "#F3D994",
        linewidth = 2
    )

    lines!(
        ax4,
        x_crisis[150:250];
        color = "#F3D994",
        linewidth = 2
    )

    # Shared axes
    linkxaxes!(ax3, ax4)
    linkyaxes!(ax3, ax4)

    # Hide y-axis of ax4
    hideydecorations!(ax4; grid = false)

    # ==================================================
    # Layout adjustments
    # ==================================================

    colgap!(fig.layout, 15)

    colgap!(fig.layout, 3, 55)

    colsize!(fig.layout, 1, Fixed(65))

    return fig
end

filename = "data_designed.jld2"
@load filename na step_each a_list_random A W_in W_b Wout pred_train rstate0 dim_reservoir dim_system beta rho leaking density bias
pts_bif_rc = generated_trajectory(A, W_in, Wout, leaking, rstate0, bias, W_b)
result = detect_interior_crisis(pts_bif_rc)
println(
    "Interior crisis = ",
    result.crisis_point
)

fig = plot_crisis_histograms(pts_bif_rc, result)
CairoMakie.save("interior_crisis.png", fig)
fig