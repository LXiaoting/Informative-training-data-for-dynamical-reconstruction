#### plot for 'periodic_predict_chaotic_LE'
using JLD2
using CairoMakie
using LaTeXStrings

# Load data

na = 80
step_each = 1000
nrepeat = 50
a_max = 3.354
folders = [
    "results_periodic_predict_chaotic_LE_p48",
    "results_periodic_predict_chaotic_LE_p1248"
]
titles = [
    "Training data: period-4,8",
    "Training data: period-1,2,4,8"
]


fig = Figure(
    size = (2400, 500),
    fontsize = 22
)

axs = Axis[]



for (k, folder) in enumerate(folders)


    filename = joinpath(
        folder,
        "LE_onset_na$(na)_step$(step_each)_nrepeat$(nrepeat).jld2"
    )

    @load filename a_LE_list LE_true LE_rc_all LE_rc_mean LE_rc_min LE_rc_max a_onset_true a_onset_rc


    
    idx = findall(a_LE_list .<= a_max)

    a_plot = a_LE_list[idx]

    LE_true_plot = LE_true[idx]

    LE_rc_mean_plot = LE_rc_mean[idx]

    LE_rc_min_plot = LE_rc_min[idx]

    LE_rc_max_plot = LE_rc_max[idx]

    color_cubic = "#63B7DE"
    color_prediction = "#F39A9D"
   
    ax = Axis(
        fig[1, k],

        title = titles[k],

        xlabel = L"a",

        ylabel = k == 1 ? L"\lambda_{\max}" : "",

        titlesize = 32,
        xlabelsize = 40,
        ylabelsize = 40,
        xticklabelsize = 25,
        yticklabelsize = 25,

        xgridvisible = false,
        ygridvisible = false,

        xminorticksvisible = true,
        yminorticksvisible = true,

        xminorgridvisible = false,
        yminorgridvisible = false
    )

    push!(axs, ax)



    band!(
        ax,
        a_plot,
        LE_rc_min_plot,
        LE_rc_max_plot,

        color = (color_prediction, 0.20)
    )


    lines!(
        ax,
        a_plot,
        LE_true_plot,

        color = color_cubic,
        linewidth = 5,

        label = "Cubic map"
    )


   

    lines!(
        ax,
        a_plot,
        LE_rc_mean_plot,

        color = color_prediction,
        linewidth = 5,

        label = "RC mean"
    )



    hlines!(
        ax,
        [0.0],

        linestyle = :dash,
        color = (:black, 0.65),
        linewidth = 1.5
    )


 

    vlines!(
        ax,
        [a_onset_true],

        linestyle = :dash,
        color = "#4F92B2",
        linewidth = 2
    )


    

    vlines!(
        ax,
        [a_onset_rc],

        linestyle = :dash,
        color = "#C27B7E",
        linewidth = 2
    )



    y_top = maximum(
        vcat(
            LE_true_plot,
            LE_rc_max_plot
        )
    )

    text!(
        ax,
        a_onset_true+0.004,
        y_top * -1.93,

        text = "$(round(a_onset_true, digits=4))",

        align = (:right, :top),

        fontsize = 30,

        color = :black
    )


    text!(
        ax,
        a_onset_rc+0.001,
        y_top * -1.93,

        text = "$(round(a_onset_rc, digits=4))",

        align = (:left, :top),

        fontsize = 30,

        color = :black
    )


  
    CairoMakie.xlims!(
        ax,
        minimum(a_plot),
        a_max
    )

    ax.xticks = [
        3.30,
        3.31,
        3.32,
        3.33,
        3.34,
        3.35
    ]




    if k == 1

        axislegend(
            ax,

            position = :rb,

            framevisible = false,

            labelsize = 30
        )

    end


    if k == 2
        println("LE_rc_min_plot = ")
        println(LE_rc_min_plot)
    end

end




linkxaxes!(
    axs...
)



rowgap!(
    fig.layout,
    15
)




save(
    "results_periodic_predict_chaotic_LE/periodic_predict_chaotic_LE.png",
    fig,
    px_per_unit = 3
)

save(
    "results_periodic_predict_chaotic_LE/periodic_predict_chaotic_LE.pdf",
    fig
)

display(fig)

