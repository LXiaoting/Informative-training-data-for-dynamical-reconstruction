##### learning periodic data to predict chaos and find the onset of chaos, as well as comparsion of LE between cubic map and RC
using Random
using LinearAlgebra
using SparseArrays
using Arpack
using Statistics
using Plots
using PyCall
using JLD2
using StatsBase

## data data_generation
function data_generated(na, step_each, na1, na2, na3)
    # step_each = 40
    transient_step_each = 5000
    nt = step_each + transient_step_each
    timesteps = na*nt

    a_list1 = collect(3.2880:0.0001:3.2993)
    a_list_random1 = sample(a_list1, na1; replace=false)
    a_list2 = collect(3.2365:0.0001:3.2878)
    a_list_random2 = sample(a_list2, na2; replace=false)
    a_list3 = collect(2:0.0001:3.23)
    a_list_random3 = sample(a_list3, na3; replace=false)
    a_list_random = vcat(a_list_random1,a_list_random2,a_list_random3)

    data_list = zeros(2*na,nt)
    for (i, a) in enumerate(a_list_random)
            x = 0.5
        for t in 1:nt
            x = (a - 1) * x - a * x^3
            data_list[2i-1,t] = x
        end
            x = -0.5
        for t in 1:nt
            x = (a - 1) * x - a * x^3
            data_list[2i,t] = x
        end
    end

    data_list = data_list[:,transient_step_each+1:end]
    data_x = reshape(permutedims(data_list), 1, :)
    data_list_w = reshape(permutedims(data_list[:,31:end]), 1, :)

    a_list_random = repeat(a_list_random, inner=2)
    data_a = a_list_random .* ones(size(a_list_random,1),step_each)
    data_a_w = reshape(permutedims(data_a[:,31:end]), 1, :)
    data_a = reshape(permutedims(data_a), 1, :)
    
    data = [data_x;data_a]
    data_w = [reshape(permutedims(data_list_w), 1, :);reshape(permutedims(data_a_w), 1, :)]

    return data, data_w, a_list_random,  nt
end

## training
function reservoir_computer_training(dim_reservoir, dim_system, W_b, W_in, A, rho, density, beta, data, data_w,  alpha, bias, na, step_each)
    

    # training
    train_length =  2 * na * step_each
    r_all_total = zeros(dim_reservoir, train_length)
    segment_length = step_each
    for ni in 1:2*na
    r_all = zeros(dim_reservoir, segment_length + 1)
    for ti in 1:segment_length
        r_all[:, ti+1] = (1 - alpha) .* r_all[:, ti] .+ alpha .* tanh.(A * r_all[:, ti] .+ W_in * data[1, (ni-1)*segment_length+ti] .+ W_b .* (data[2, (ni-1)*segment_length+ti] - bias))
    end
    r_all_total[:,(ni-1)*segment_length+1:ni*segment_length] = r_all[:,1:end-1]
    end

    # washout in reservoir state

    ranges2 = [
        (segment_length*k + 1, segment_length*k + 30)
        for k in 0:(2*na-1)
    ]

    remove_cols2 = Int[]
    for (c,b) in ranges2
        append!(remove_cols2, c:b)
    end

    keep3 =
    setdiff(
        1:size(r_all_total,2),
        remove_cols2
    )

    r_out = r_all_total[:, keep3]



    rstate0 = r_out[:,end]
    r_train = r_out[:,1:end]

    y_train = reshape(data_w[1, 1:size(r_out,2)], 1, :)
    
    Wout = y_train * r_train' * inv(r_train * r_train' + beta * I(dim_reservoir))
    pred_train = Wout * r_train

    return  Wout, pred_train, rstate0

end


function RC_output(a, alpha, A, W_in, W_b, r, Wout, bias)

    r = (1 - alpha) .* r .+
            alpha .* tanh.(
                A * r .+
                W_in * Wout * r .+
                W_b .* (a - bias)
            )
    x = Wout*r
    return r, x
end

## RC_jacobian

function RC_jacobian(a,
                      alpha,
                      A,
                      W_in,
                      W_b,
                      r,
                      Wout,
                      bias)

    N = length(r)

    # z inside tanh
    z = A*r .+
        W_in*(Wout*r) .+
        W_b .* (a-bias)


    # derivative of tanh
    d = 1 .- tanh.(z).^2


    # effective recurrent matrix
    M = A + W_in*Wout


    J = (1-alpha)*I(N) +
        alpha*(Diagonal(d)*M)


    return Matrix(J)

end

## LE of RC
function LE_RC(a,
                  alpha,
                  A,
                  W_in,
                  W_b,
                  Wout,
                  bias,
                  rstate0;
                  transient=5000,
                  steps=5000)


    N = size(A,1)

    r = copy(rstate0)

    # drive to attractor
    for i in 1:transient

        r, x = RC_output(a,
                         alpha,
                         A,
                         W_in,
                         W_b,
                         r,
                         Wout,
                         bias)

    end


    v = randn(N)
    v ./= norm(v)

    lyap_sum = 0.0



    # Benettin QR loop

    for i in 1:steps

        # Jacobian
        J = RC_jacobian(a,
                        alpha,
                        A,
                        W_in,
                        W_b,
                        r,
                        Wout,
                        bias)

        # Tangent evolution
        v = J * v

        # Norm
        nv = norm(v)

        # Avoid log(0)
        nv = max(nv, 1e-12)

        # Accumulate
        lyap_sum += log(nv)

        # Renormalize
        v ./= nv

        # update reservoir
        r, x = RC_output(a,
                         alpha,
                         A,
                         W_in,
                         W_b,
                         r,
                         Wout,
                         bias)


    end



    return lyap_sum / steps

end

## cubic map
function cubicmap(x, a)
    return (a-1)*x - a*x^3
end

## LE of cubic map
function LE_cubic(a;
                  x0=0.2,
                  transient=5000,
                  steps=5000)

    x = x0

    # remove transient
    for i in 1:transient
        x = cubicmap(x,a)
    end

    le = 0.0

    for i in 1:steps

        dfdx = abs((a-1) - 3*a*x^2)

        dfdx = max(dfdx,1e-12)

        le += log(dfdx)

        x = cubicmap(x,a)

    end

    return le/steps

end



dim_reservoir = 400
dim_system = 1
beta = 5e-4
step_each = 1000
rho = 0.7525
W_in_scale = 2.0865546126810197
W_b_scale = 0.5
alpha = 0.2
density = 0.6567219688129042
bias = 1.3717423221888612
# a_LE_list = 3.5
nrepeat = 50
na1=40
na2=20
na3=20
na=na1+na2+na3

Random.seed!(47)

A = zeros(dim_reservoir, dim_reservoir)

    for i in 1:dim_reservoir
    for j in i+1:dim_reservoir

        if rand() < density

            w = rand()

            A[i,j] = w
            A[j,i] = w

        end
    end
    end


    eig_D = maximum(abs.(eigvals(A)))
    A .= (rho / abs(eig_D)) .* A

   
    Random.seed!(36)
    W_b = W_b_scale.* (2 .* rand(dim_reservoir) .- 1)
   

    # W_in
    Random.seed!(85)
    W_in = W_in_scale .* (2 .* rand(dim_reservoir, dim_system) .- 1)

a_LE_list = collect(3.3:0.001:3.35)
println("Computing cubic map LLE...")
LE_true =
[
    LE_cubic(a)
    for a in a_LE_list
]
# find onset chaos
########################################################
idx_true =
findfirst(
    LE_true .> 0
)
a_onset_true =
a_LE_list[idx_true]
println(
"True onset of chaos = ",
a_onset_true
)


LE_rc_all = zeros(
    nrepeat,
    length(a_LE_list)
)

for i in 1:nrepeat

    println("na = $na, step = $step_each, i = $i")

        data,
        data_w,
        a_list_random,
        nt = data_generated(na,step_each,na1,na2,na3)
        println(a_list_random[1:10])

        Wout,
        pred_train,
        rstate0 = reservoir_computer_training(dim_reservoir, dim_system, W_b, W_in, A, rho, density, beta, data, data_w,  alpha, bias, na, step_each)


        LE_rc = Float64[]

         for (j, a) in enumerate(a_LE_list)

        LE_rc =
            LE_RC(
                a,
                alpha,
                A,
                W_in,
                W_b,
                Wout,
                bias,
                rstate0
            )

        LE_rc_all[
            i,
            j
        ] = LE_rc


    end


end

LE_rc_mean =
    vec(
        mean(
            LE_rc_all,
            dims = 1
        )
    )


LE_rc_min =
    vec(
        minimum(
            LE_rc_all,
            dims = 1
        )
    )


LE_rc_max =
    vec(
        maximum(
            LE_rc_all,
            dims = 1
        )
    )

idx_rc =
    findfirst(
        LE_rc_mean .> 0
    )


if idx_rc === nothing

    println(
        "No RC onset of chaos found."
    )

    a_onset_rc = NaN

else

    a_onset_rc =
        a_LE_list[idx_rc]


    println(
        "RC onset of chaos = ",
        a_onset_rc
    )

end




mkpath("results_periodic_predict_chaotic_LE_p1248")

outfile = joinpath(
    "results_periodic_predict_chaotic_LE_p1248",
    "LE_onset_na$(na)_step$(step_each)_nrepeat$(nrepeat).jld2"
)

@save outfile a_LE_list LE_true LE_rc_all LE_rc_mean LE_rc_min LE_rc_max a_onset_true a_onset_rc

println()
println(
    "Results saved to: ",
    outfile
)