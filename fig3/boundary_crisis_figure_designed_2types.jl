using Random
using LinearAlgebra
using SparseArrays
using Arpack
using Statistics
using Plots
using JLD2
using StatsBase
using CairoMakie

function data_generated_prediction(a;  predict_length = 100)
    data_list_prediction = zeros(1,predict_length)
    x = 2*rand() - 1
    for t in 1:predict_length
        x = (a - 1) * x - a * x^3
        data_list_prediction[t] = x
    end
    # data_list_prediction = data_list_prediction[:,end-predict_length+1:end]
    return data_list_prediction
end

function reservoir_computer_predicting(dim_reservoir, dim_system, A, W_in, W_b, Wout,  alpha, bias, na, a, data_list_prediction; predict_length = 3000)
    prediction = zeros(predict_length)
    r = zeros(dim_reservoir)
    for ti in 1:1:30
        r = (1 - alpha) .* r .+ alpha .* tanh.(A * r .+ W_in * data_list_prediction[1, ti] .+ W_b * (3.9- bias))
    end

    predict_y = data_list_prediction[31]
    prediction[1, :] .= predict_y
    for ti in 1:predict_length-1
        r = (1 - alpha) .* r .+ alpha .* tanh.(A * r .+ W_in * predict_y .+ W_b * (a - bias))
        predict_y = (Wout * r)[1]
        prediction[ti+1] = predict_y
    end
    
    return prediction
    
end


a_chaos = 3.9
a_pre = 3.95
a_post = 4.04
filename = "data_designed.jld2"
@load filename na step_each a_list_random A W_in W_b Wout pred_train rstate0 dim_reservoir dim_system beta rho leaking density bias
data_list_prediction = data_generated_prediction(a_chaos)
prediction_pre = reservoir_computer_predicting(dim_reservoir, dim_system, A, W_in, W_b, Wout,  leaking, bias, na, a_pre, data_list_prediction)
prediction_post = reservoir_computer_predicting(dim_reservoir, dim_system, A, W_in, W_b, Wout,  leaking, bias, na, a_post, data_list_prediction)
prediction_pre = prediction_pre[200:1200]
prediction_post = prediction_post[200:1200]

step_each_short = 80
Wout_short = let
    segment_parameters = length(a_list_random) == na ?
        repeat(a_list_random, inner = 2) : a_list_random
    @assert length(segment_parameters) == 2 * na
    states = zeros(dim_reservoir, 2 * na * (step_each_short - 30))
    targets = zeros(1, size(states, 2))
    column = 0
    for (segment, a) in enumerate(segment_parameters)
        x = isodd(segment) ? 0.5 : -0.5
        for _ in 1:5000
            x = (a - 1) * x - a * x^3
        end
        r = zeros(dim_reservoir)
        for ti in 1:step_each_short
            x = (a - 1) * x - a * x^3
            if ti > 30
                column += 1
                states[:, column] = r
                targets[1, column] = x
            end
            r = (1 - leaking) .* r .+ leaking .* tanh.(A * r .+ W_in * x .+ W_b .* (a - bias))
        end
    end
    targets * states' * inv(states * states' + beta * I(dim_reservoir))
end
prediction_post_short = reservoir_computer_predicting(
    dim_reservoir, dim_system, A, W_in, W_b, Wout_short,
    leaking, bias, na, a_post, data_list_prediction
)[200:1200]

nbins = 100
xmin = min(minimum(prediction_pre), minimum(prediction_post))
xmax = max(maximum(prediction_pre), maximum(prediction_post))
edges = range(xmin, xmax; length = nbins + 1)


fig = Figure(size = (2200, 450))
density_post_layout = GridLayout(fig[1, 3])
time_post_layout = GridLayout(fig[1, 5])

    Label(
    fig[1, 1],
    "Boundary",
    fontsize = 32,
    rotation = pi/2,
    halign = :center,
    valign = :center,
    tellwidth = false,
    tellheight = false
    )

    ax1 = Axis(
        fig[1, 2],
        xlabel = L"x",
        ylabel = L"\rho",
        xgridvisible = false,
        ygridvisible = false,
        title = "Pre-crisis",
        titlesize = 32,
        xlabelsize = 40,
        ylabelsize = 40,
        xticklabelsize = 25,
        yticklabelsize = 25,
        xticks = [-14,-10, -7, -4, -1,  1,4],
        yticks = 0:0.5:8
    )

    ax2 = Axis(
        density_post_layout[1, 1],
        xlabel = L"x",
        xgridvisible = false,
        ygridvisible = false,
        title = "Post-crisis (step=$(step_each))",
        titlesize = 22,
        tellwidth = false,
        xlabelsize = 40,
        ylabelsize = 40,
        xticklabelsize = 25,
        yticklabelsize = 25,
        xticks = [-14,-10, -7, -4, -1,  1,4]
    )


    ax3 = Axis(
        fig[1, 4],
        xlabel = "time",
        ylabel = L"x",
        xgridvisible = false,
        ygridvisible = false,
        title = "Pre-crisis",
        titlesize = 32,
        xlabelsize = 40,
        ylabelsize = 40,
        xticklabelsize = 25,
        yticklabelsize = 25,
        yticks = [-4, -3, -2, -1, 0, 1, 2, 3, 4],
        xticks = [0,250,500],
        limits = (nothing, nothing, -4, 4)
    )

    ax4 = Axis(
        time_post_layout[1, 1],
        xlabel = "time",
        xgridvisible = false,
        ygridvisible = false,
        title = "Post-crisis (step=$(step_each))",
        titlesize = 22,
        tellwidth = false,
        xlabelsize = 40,
        ylabelsize = 40,
        xticklabelsize = 25,
        yticklabelsize = 25,
        xticks = [0,250,500],
        limits = (nothing, nothing, -4, 4)
    )

    ax2_short = Axis(
        density_post_layout[1, 2],
        xlabel = L"x",
        title = "Post-crisis (step=80)", titlesize = 22,
        tellwidth = false,
        xlabelsize = 40, xticklabelsize = 25, yticklabelsize = 25,
        xgridvisible = false, ygridvisible = false,
        xticks = [-14,-10, -7, -4, -1,  1,4],
    )
    ax4_short = Axis(
        time_post_layout[1, 2],
        xlabel = "time",
        title = "Post-crisis (step=80)", titlesize = 22,
        tellwidth = false,
        xlabelsize = 40, xticklabelsize = 25, yticklabelsize = 25,
        xgridvisible = false, ygridvisible = false,
        xticks = [0, 250, 500],
        limits = (nothing, nothing, -4, 4)
    )
    # Equal halves within the original second and fourth panel slots.
    for layout in (density_post_layout, time_post_layout)
        colsize!(layout, 1, Relative(0.5))
        colgap!(layout, 15)
    end
    short_edges = range(minimum(prediction_post_short), maximum(prediction_post_short); length = nbins + 1)

    if first(short_edges) == last(short_edges)
        short_edges = range(first(short_edges) - 0.01, last(short_edges) + 0.01; length = nbins + 1)
    end
    CairoMakie.hist!(ax2_short, prediction_post_short;
        bins = short_edges, normalization = :pdf, color = "#B97858")
    CairoMakie.lines!(ax4_short, prediction_post_short[1:500]; color = "#B97858")
    hideydecorations!(ax2_short; grid = false)
    hideydecorations!(ax4_short; grid = false)

    
    CairoMakie.hist!(
        ax1,
        prediction_pre;
        bins = edges,
        normalization = :pdf,
        color = "#B97858"
    )
    

    CairoMakie.hist!(
        ax2,
        prediction_post;
        bins = edges,
        normalization = :pdf,
        color = "#B97858"
    )

    linkxaxes!(ax1, ax2, ax2_short)
    linkyaxes!(ax1, ax2, ax2_short)

    hideydecorations!(ax2; grid = false)


    CairoMakie.lines!(
        ax3,
        prediction_pre[1:500];
        color = "#B97858"
    )

    CairoMakie.lines!(
        ax4,
        prediction_post[1:500];
        color = "#B97858"
    )
    linkxaxes!(ax3, ax4, ax4_short)
    linkyaxes!(ax3, ax4, ax4_short)

    # Hide y-axis of ax4
    hideydecorations!(ax4; grid = false)


    colgap!(fig.layout, 15)

    colgap!(fig.layout, 3, 55)

    colsize!(fig.layout, 1, Fixed(65))

    
    CairoMakie.save("boundary_crisis.png", fig)
    fig