#### bifurcation diagram of chua circuits
using LaTeXStrings
using CairoMakie
using OrdinaryDiffEqLowOrderRK

# --------------------------
# cubic chua circuits
# --------------------------
# dx/dt = α * (y - f)
# dy/dt = x - y + z
# dz/dt = -β * y
# f = a * x + b * x^3


function chua!(du, u, p, t)
    x, y, z = u
    α, β, a, b = p
    f = a * x + b * x^3
    du[1] = α * (y - f)
    du[2] = x - y + z
    du[3] = -β * y
    return nothing
end


# --------------------------
# bifurcation scan
# --------------------------

function bifurcation_chua(α_values, β, a, b, dt, transient, record_steps)

    # storage
    α_plot = Float64[]
    x_plot = Float64[]

    tspan = (0.0, (transient + record_steps) * dt)
    save_times = range(transient * dt, step = dt, length = record_steps + 1)

    
    for α in α_values
        # u0 = (1.7, 0.4, -1.6)
        for u0 in ((1.7, 0.4, -1.6), (-1.7, -0.4, 1.6))

            # symmetric initial conditions: u and -u
            p = (α, β, a, b)
            prob = ODEProblem(chua!, collect(u0), tspan, p)

            # integrate with fixed-step RK4; only save x after the transient
            sol = solve(
                prob, RK4(),
                dt = dt,
                adaptive = false,
                saveat = save_times,
                # save_idxs = 1,
                save_start = false,
                save_everystep = false,
                dense = false
            )
            # u0 = copy(sol.u[end])     # carry x, y and z to the next parameter
            x = [u[1] for u in sol.u]

            
            # keep a single point when the trajectory reaches an equilibrium
            if maximum(x) - minimum(x) < 1.0e-7
                push!(α_plot, α)
                push!(x_plot, x[end])
                continue
            end

            jump_idx, extrema_idx, extrema_value = extrema(x)
            append!(α_plot, fill(α, length(extrema_value)))
            append!(x_plot, extrema_value)
            
        end
    end
    return α_plot, x_plot
end

## positive scroll-->min; negative scroll-->max 
function extrema(
    x;
    x_pos_threshold = 1.5,
    x_neg_threshold = -1.5
)

    
    n = length(x)

    # state:
    #   +1 = positive scroll
    #   -1 = negative scroll
    #    0 = not determined yet
    state = zeros(Int, n)

    jump_idx = Int[]
    jump_direction = Tuple{Int, Int}[]

    extrema_idx = Int[]
    extrema_value = Float64[]

    # ========================================================
    # Step 1: determine initial scroll
    # ========================================================

    current_state = 0

    if x[1] >0
            current_state = +1
            state[1] = current_state        

    elseif x[1] <0
            current_state = -1
            state[1] = current_state

    end

    if current_state == 0
        println("current state = 0")
    end

    for i in 2:n
        previous_state = current_state
        if x[i] >= x_pos_threshold
            current_state = +1
            state[i] = current_state
        elseif x[i] <= x_neg_threshold
            current_state = -1
            state[i] = current_state
        else
            current_state = previous_state
            state[i] = current_state
        end
    end



    # ========================================================
    # Step 2: find jump point
    # ========================================================

    for i in 2:n-1
        current_state = state[i]
        previous_state = state[i-1]

        if current_state != previous_state

            push!(jump_idx, i)

            push!(
                jump_direction,
                (previous_state, current_state)
            )
        end

        if state[i] == +1

            if x[i] < x[i-1] &&
               x[i] <= x[i+1]

                push!(extrema_idx, i)
                push!(extrema_value, x[i])
            end


        # Negative scroll: local maximum
        elseif state[i] == -1

            if x[i] > x[i-1] &&
               x[i] >= x[i+1]

                push!(extrema_idx, i)
                push!(extrema_value, x[i])
            end
        end

        
    end


    return jump_idx, extrema_idx, extrema_value
end


β = 10.0
a = -0.4#-0.38
b = 0.18
α_values =6.6:0.001:7.0
dt = 0.1
transient = 50000      
record_steps = 10000   

α_plot, x_plot = bifurcation_chua(α_values, β, a, b, dt, transient, record_steps)


# --------------------------
# plot
# --------------------------
fig =
        Figure(
            size = (800, 500)
        )


    ax =
        Axis(
            fig[1, 1],
            title = "Chua's circuit",
            xlabel = L"\alpha",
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
scatter!(
        ax,
        vec(α_plot),
        vec(x_plot),

        markersize = 1.2,

        color =
            RGBAf(
                36/255,
                52/255,
                71/255,
                0.60
            )
    )

display(fig)

save("bifurcation_diagram_chua.png",fig,px_per_unit = 3)
save("bifurcation_diagram_chua.pdf",fig)
