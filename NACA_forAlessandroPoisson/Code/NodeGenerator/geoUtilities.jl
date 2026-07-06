number_of_locations(locations::Matrix) = size(locations, 1)
get_location(locations::Matrix, ix_location, dim) = locations[ix_location, dim]