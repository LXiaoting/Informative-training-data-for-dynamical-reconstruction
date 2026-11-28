### bifurcation diagram of cubic map

using NLsolve
using LinearAlgebra

using LaTeXStrings
using Measures
using CairoMakie



function cubic(x, a)
    return (a - 1) * x - a * x^3
end

function F!(F, z, a)

    x = z[1]

    F[1] = cubic(x, a) - x

end

function derivative(x, a)

    return (a - 1) - 3a*x^2

end


a_values = 1.5:0.001:4


transient = 3000
record_steps = 50

# storage
a_plot1 = Float64[]
x_plot1 = Float64[]
a_plot2 = Float64[]
x_plot2 = Float64[]



for a in a_values

    x = 0.5

    # remove transient
    for i in 1:transient
        x = cubic(x, a)
    end

    # record attractor
    for i in 1:record_steps

        x = cubic(x, a)

        push!(a_plot1, a)
        push!(x_plot1, x)

    end
    x = -0.5


    for i in 1:transient
        x = cubic(x, a)
    end


    for i in 1:record_steps

        x = cubic(x, a)

        push!(a_plot2, a)
        push!(x_plot2, x)

    end
end



fig =
        Figure(
            size = (800, 500)
        )


    ax =
        Axis(
            fig[1, 1],
            title = "Cubic map",
            xlabel = L"a",
            ylabel = L"x",
            titlesize = 32,
            xlabelsize = 40,
            ylabelsize = 40,

            xticklabelsize = 25,
            yticklabelsize = 25,

            xgridvisible = false,
            ygridvisible = false,

            xminorticksvisible = true,
            yminorticksvisible = true
        )
CairoMakie.scatter!(
        ax,
        vec(a_plot1),
        vec(x_plot1),

        markersize = 1.2,

        color =
            RGBAf(
                36/255,
                52/255,
                71/255,
                0.60
            )
    )
CairoMakie.scatter!(
        ax,
        vec(a_plot2),
        vec(x_plot2),

        markersize = 1.2,

        color =
            RGBAf(
                36/255,
                52/255,
                71/255,
                0.60
            )
    )


 

    CairoMakie.xlims!(
        ax,
        1.5,
        4.1
    )
CairoMakie.ylims!(
        ax,
        -1.10,
        1.10
    )

    display(fig)

save("bifurcation_diagram_cubic.png",fig,px_per_unit = 3)
save("bifurcation_diagram_cubic.pdf",fig)

