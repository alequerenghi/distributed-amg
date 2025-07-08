struct Octree
    pointers_child  ::Matrix{UInt32} # cambiato in UInt32
    pointers_parent ::Vector{UInt32} # cambiato in UInt32
    xyz_box_center  ::Matrix{Float32} # cambiato in UInt32 # POI TOGLIERE?
    box_size        ::Vector{Float32}
    N_nodes_in_box  ::Vector{Float32}
    write_ix        ::Vector{UInt32} # cambiato in UInt32

    # Inizializzazione con N0 nodi NO!
    function Octree(N0::Integer)
        pointers_child  = zeros( UInt32, N0, 8)
        pointers_parent = zeros( UInt32, N0)
        xyz_box_center  = zeros(Float32, N0, 3)
        box_size        = zeros(Float32, N0)
        N_nodes_in_box  = zeros(Float32, N0)
        write_ix        = UInt32.( [2] )

        new( pointers_child  ,
             pointers_parent ,
             xyz_box_center  ,
             box_size        ,
             N_nodes_in_box  ,
             write_ix )
    end

    # Per aumento dimensioni
    function Octree(pointers_child, pointers_parent, xyz_box_center, box_size, N_nodes_in_box, list_ptrs_write_ix)
                new(pointers_child, pointers_parent, xyz_box_center, box_size, N_nodes_in_box, list_ptrs_write_ix)
    end
end
Base.length(OT::Octree) = length(OT.pointers_parent)

double_space(v) = [ v ; zero(eltype(v))*v ]
function increase_space_octree(OT)
    return Octree( double_space(OT.pointers_child)  ,
                   double_space(OT.pointers_parent) ,
                   double_space(OT.xyz_box_center)  ,
                   double_space(OT.box_size)        ,
                   double_space(OT.N_nodes_in_box)  ,
                   OT.write_ix )
end

struct ListDataStructure
    list          ::Vector{UInt32} # cambiato in UInt32
    read_write_ix ::Vector{UInt32} # cambiato in UInt32

    # Inizializzazione con N_triangles
    function ListDataStructure(list)
        N              = length(list)
        list0          = [ list; list ]
        read_write_ix0 = UInt32.( [1; N+1] )
        new(list0, read_write_ix0)
    end

    # Per aumento dimensioni
    function ListDataStructure(list, read_write_ix)
                           new(list, read_write_ix)
    end
end

function increase_space_list(list)
    return ListDataStructure(double_space(list.list), list.read_write_ix)
end

function octree_leaves_list(OT, additional_condition...)
    length_OT   = length(OT.pointers_parent)
    N_nodes_OT  = OT.write_ix[1] - 1
    leaves_bool = OT.pointers_child[:,1] .== 0
    if length(additional_condition) > 0
        leaves_bool .&= additional_condition[1]
    end
    leaves  = UInt32.( findall(leaves_bool[1:N_nodes_OT]) )
    list    = ListDataStructure(leaves)
    in_list = fill(false, length_OT)
    in_list[leaves] .= true
    return (list, in_list)
end

function octree_check(OT, show_flag...)
    show_flag = length(show_flag) == 1 && show_flag[1] == true
    ix1 = OT.write_ix[1] - 1
    n_nok = 0
    for parent = 1 : ix1
        check = true ;
        if OT.pointers_child[parent,1] != 0
            for i = 1 : 8
                child = OT.pointers_child[parent,i]
                if OT.pointers_parent[child] != parent ; check = false ; end
            end
        else
            parent_parent = OT.pointers_parent[parent]
            sub_check = false
            for i = 1 : 8
                child = OT.pointers_child[parent_parent,i]
                if child == parent ; sub_check = true ; end
            end
            if sub_check == false ; check = false ; end
        end
        if check == false
            n_nok += 1
            if show_flag ; @printf("%d ", parent) ; end
        end
    end
    return show_flag ? n_nok : n_nok == 0
end

direction_child = UInt8[ 1 3 5 7 ;
                         2 4 6 8 ;
                         1 2 5 6 ;
                         3 4 7 8 ;
                         1 2 3 4 ;
                         5 6 7 8 ]

opposite_direction_child = UInt8[ 2 ; 1 ; 4 ; 3 ; 6 ; 5 ]

function neighbor_octree(OT::Octree, ix_OT, direction)
    parent = OT.pointers_parent[ix_OT]
    opposite_direction = opposite_direction_child[direction]
    if ix_OT == 1
        return zero( UInt32 )
    end
    i = 1
    while i <= 4 && ix_OT != OT.pointers_child[parent,direction_child[direction,i]]
        i += 1
    end
    if i < 5
        return OT.pointers_child[parent,direction_child[opposite_direction,i]]
    end
    parent_neighbor = neighbor_octree(OT, parent, direction)
    if parent_neighbor == 0 || OT.pointers_child[parent_neighbor,1] == 0
        return parent_neighbor
    end
    i = 1
    while i <= 4 && ix_OT != OT.pointers_child[parent,direction_child[opposite_direction,i]]
        i += 1
    end
    return OT.pointers_child[parent_neighbor,direction_child[direction,i]]
end

struct QueryPointTdata
    box_center::Vector{Float32}
    function QueryPointTdata()
        box_center = Vector{Float32}(undef, 3)
        new(box_center)
    end
end

function query_point(OT, x::Vector{Float32}, QP_tdata::QueryPointTdata)
    ix          = UInt32(1)
    box_h       = 0.5f0
    box_center  = QP_tdata.box_center
    box_center .= 0.5f0
    while OT.pointers_child[ix] != 0
        ix     = OT.pointers_child[ix]
        box_h *= 0.5f0
        if x[1]>=box_center[1] ; ix += UInt32(1) ; box_center[1] += box_h ; else box_center[1] -= box_h ; end
        if x[2]>=box_center[2] ; ix += UInt32(2) ; box_center[2] += box_h ; else box_center[2] -= box_h ; end
        if x[3]>=box_center[3] ; ix += UInt32(4) ; box_center[3] += box_h ; else box_center[3] -= box_h ; end
    end
    return ix
end
