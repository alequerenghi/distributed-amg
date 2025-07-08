if !(@isdefined basic_BC_dictionary)
    const basic_BC_dictionary = Dict(:Dirichlet => (α=1, β=0),
                                     :Neumann   => (α=0, β=1))
end

struct BC
    α # can be a constant or a function γ(x,y,z)
    β # "
    γ # "
end
function BC(BC_type::Symbol, γ)
    coeff = basic_BC_dictionary[BC_type]
    return BC(coeff.α, coeff.β, γ)
end
evaluate_BC_field(input, x,y,z) = isa(input, Number) ? input : input(x,y,z)
is_Dirichlet(this_BC::BC) = evaluate_BC_field(this_BC.β, 0,0,0)==0

struct BoundaryData
    α::Vector{Float64}
    β::Vector{Float64}
    γ::Vector{Float64}
    function BoundaryData(node_data)
        N_boundary_nodes = node_data.N_boundary_nodes
        α =  ones(N_boundary_nodes) # inizializzazioni con Dirichlet BC omogenee
        β = zeros(N_boundary_nodes)
        γ = zeros(N_boundary_nodes)
        new(α, β, γ)
    end
end
# Creazione da simbolo BC_type, α β costanti
function BoundaryData(node_data, BC_type::Symbol)
    boundary_data    = BoundaryData(node_data)
    coeff            = basic_BC_dictionary[BC_type]
    boundary_data.α .= coeff.α # costanti
    boundary_data.β .= coeff.β # costanti
    boundary_data.γ .= 0
    return boundary_data
end

struct FFboundaryData # Fluid Flow
    uvw::Vector{BoundaryData}
      p::BoundaryData
      φ::BoundaryData
    function FFboundaryData(node_data)
        bd_uvw = [ BoundaryData(node_data) for dim = 1:3 ]
        bd_p   =   BoundaryData(node_data)
        bd_φ   =   BoundaryData(node_data)
        new(bd_uvw, bd_p, bd_φ)
    end
end

# Singolo campo scalare
function set_BC_from_boundary_symbol!(boundary_data::BoundaryData, node_data, boundary_symbol, this_BC::BC)
    boundary_node_id = node_data.boundary_dictionary[boundary_symbol]
    for boundary_node = 1 : node_data.N_boundary_nodes
        if node_data.boundary_node_id[boundary_node] == boundary_node_id
            node = node_data.boundary2global_ix[boundary_node]
            x = Float64( node_data.xyz[node,1] )
            y = Float64( node_data.xyz[node,2] )
            z = Float64( node_data.xyz[node,3] )
            boundary_data.α[boundary_node] = evaluate_BC_field(this_BC.α, x,y,z)
            boundary_data.β[boundary_node] = evaluate_BC_field(this_BC.β, x,y,z)
            boundary_data.γ[boundary_node] = evaluate_BC_field(this_BC.γ, x,y,z)
        end
    end
    return nothing
end

function set_BC_from_boundary_symbol!(FF_boundary_data::FFboundaryData, node_data, boundary_symbol, FF_BC)
    # u,v,w
    for dim = 1:3
        set_BC_from_boundary_symbol!(FF_boundary_data.uvw[dim], node_data, boundary_symbol, FF_BC.uvw[dim])
    end

    # Neumann on pressure if Dirichlet on the cartesian component of velocity along the normal (NB: symmetry BC on velocity only on axis-aligned planes)
    boundary_node_id    = node_data.boundary_dictionary[boundary_symbol]
    first_boundary_node = findfirst(node_data.boundary_node_id .== boundary_node_id)
    n     = node_data.boundary_normals[first_boundary_node,:]
    dim_n = argmax(abs.(n))
    BC_type_p = is_Dirichlet(FF_BC.uvw[dim_n]) ? :Neumann : :Dirichlet

    # p, φ
    set_BC_from_boundary_symbol!(FF_boundary_data.p, node_data, boundary_symbol, BC(BC_type_p,FF_BC.γ_p))
    set_BC_from_boundary_symbol!(FF_boundary_data.φ, node_data, boundary_symbol, BC(BC_type_p,0))
    return nothing
end

function updateBoundaryData!(boundary_data, node_data, BCs_dictionary)
    for boundary_symbol ∈ keys(BCs_dictionary)
        BC_ = BCs_dictionary[boundary_symbol]
        set_BC_from_boundary_symbol!(boundary_data, node_data, boundary_symbol, BC_)
    end
    return nothing
end

function getFFboundaryConditions(geometryParameters, problemParameters)
    ffParameters = getFFparameters(problemParameters, geometryParameters)
    #Δpressure    = -ffParameters.px * problemParameters.numberOfModules

    zeroDirichlet = BC(:Dirichlet, 0)
    zeroNeumann   = BC(:Neumann, 0)
    noSlip        = [zeroDirichlet, zeroDirichlet, zeroDirichlet]
    #uInlet        = [zeroNeumann, zeroNeumann, zeroNeumann]
    uInlet        = [BC(:Dirichlet, 1), zeroDirichlet, zeroDirichlet]
    uOutlet       = [zeroNeumann, zeroNeumann, zeroNeumann]
    #=
    BCdictionary  = Dict(:TPMS   => (uvw=noSlip,  γ_p=0),
                         :inlet  => (uvw=uInlet,  γ_p=Δpressure),
                         :outlet => (uvw=uOutlet, γ_p=0))
    =#
    BCdictionary  = Dict(:TPMS   => (uvw=noSlip,  γ_p=0),
                         :inlet  => (uvw=uInlet,  γ_p=0),
                         :outlet => (uvw=uOutlet, γ_p=0))
    return BCdictionary
end

function getConstTboundaryConditions(geometryParameters, problemParameters)
    #ffParameters = getFFparameters(problemParameters, geometryParameters)

    BCdictionary  = Dict(:TPMS   => BC(:Dirichlet, 0),
                         :inlet  => BC(:Dirichlet, 1),
                         :outlet => BC(:Neumann,   0))
    return BCdictionary
end

function getβ(Re, geometryParameters)
    L   = 1   # 1 m, Julia domain
    u0  = 1   # 1 m/s, target velocity for Δt = const
    rho = 1   # 1 kg/m³, fixed
    Ac = geometryParameters.inletArea
    As = geometryParameters.surfaceArea
    f  = 1.596 * (Re/40)^(-0.732) # stima
    l  = Ac * L / As
    β  = (f * rho * u0^2) / (2 * l)
    return β
end

mutable struct FFparameters
    ζDu::Float64
    px ::Float64
end
function getFFparameters(problemParameters, geometryParameters)
    L   = 1   # 1 m, Julia domain
    Re  = problemParameters.Re
    ζDu = geometryParameters.referenceLength / ( L * Re )
    px  = -getβ(Re, geometryParameters)
    return FFparameters(ζDu, px)
end
function updatePx!(ffParameters::FFparameters, oldRe, targetRe) 
    ffParameters.px *= (targetRe/oldRe)^(2-0.732)
    return nothing
end