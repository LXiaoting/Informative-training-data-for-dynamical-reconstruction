using Random
using LinearAlgebra
using SparseArrays
using Arpack
using Statistics
using Plots
using JLD2
using StatsBase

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
a_pre = 3.54
a_post = 3.57
filename = "data_designed.jld2"
@load filename na step_each a_list_random A W_in W_b Wout pred_train rstate0 dim_reservoir dim_system beta rho leaking density bias
data_list_prediction = data_generated_prediction(a_chaos)
prediction_pre = reservoir_computer_predicting(dim_reservoir, dim_system, A, W_in, W_b, Wout,  leaking, bias, na, a_pre, data_list_prediction)
prediction_post = reservoir_computer_predicting(dim_reservoir, dim_system, A, W_in, W_b, Wout,  leaking, bias, na, a_post, data_list_prediction)
prediction_pre = prediction_pre[end-1999:end]
prediction_post = prediction_post[end-1999:end]
nbins = 100

xmin = min(minimum(prediction_pre), minimum(prediction_post))
xmax = max(maximum(prediction_pre), maximum(prediction_post))
edges = range(xmin, xmax; length = nbins + 1)

fig = Figure(size = (2200, 450))

    Label(
    fig[1, 1],
    "Merging",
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
        xticks = [-0.8, -0.4, 0, 0.4, 0.8],
        yticks = 0:1:8,
    )

    ax2 = Axis(
        fig[1, 3],
        xlabel = L"x",
        xgridvisible = false,
        ygridvisible = false,
        title = "Post-crisis",
        titlesize = 32,
        xlabelsize = 40,
        ylabelsize = 40,
        xticklabelsize = 25,
        yticklabelsize = 25,
        xticks = [-0.8, -0.4, 0, 0.4, 0.8],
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
        yticks = [-0.8, -0.4, 0, 0.4, 0.8],
        xticks = [0,250,500]
    )

    ax4 = Axis(
        fig[1, 5],
        xlabel = "time",
        xgridvisible = false,
        ygridvisible = false,
        title = "Post-crisis",
        titlesize = 32,
        xlabelsize = 40,
        ylabelsize = 40,
        xticklabelsize = 25,
        yticklabelsize = 25,
        xticks = [0,250,500]
    )


  
    CairoMakie.hist!(
        ax1,
        prediction_pre;
        bins = edges,
        normalization = :pdf,
        color = "#E5A16F"
    )

    CairoMakie.hist!(
        ax2,
        prediction_post;
        bins = edges,
        normalization = :pdf,
        color = "#E5A16F"
    )
    linkxaxes!(ax1, ax2)
    linkyaxes!(ax1, ax2)

    # Hide y-axis of ax2
    hideydecorations!(ax2; grid = false)
    CairoMakie.lines!(
        ax3,
        prediction_pre[1:500];
        color = "#E5A16F"
    )

    CairoMakie.lines!(
        ax4,
        prediction_post[1:500];
        color = "#E5A16F"
    )
    linkxaxes!(ax3, ax4)
    linkyaxes!(ax3, ax4)
    hideydecorations!(ax4; grid = false)
    colgap!(fig.layout, 15)

    colgap!(fig.layout, 3, 55)

    colsize!(fig.layout, 1, Fixed(65))
    
    CairoMakie.save("merging_crisis.png", fig)
    fig