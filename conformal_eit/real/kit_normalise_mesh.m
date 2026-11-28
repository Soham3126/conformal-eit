function [mesh, info] = kit_normalise_mesh(mesh, centre, scale)
% Shift and scale mesh coordinates so that the tank fits in the unit disk
% (x,y); z is scaled by the same factor. If centre/scale are not given they
% are computed from this mesh (bounding-box centre in x,y; largest x,y radius).
nd = size(mesh.nodes, 2);
if nargin < 2
    c = (max(mesh.nodes(:, 1:2)) + min(mesh.nodes(:, 1:2))) / 2;
    centre = zeros(1, nd); centre(1:2) = c;
    scale = max(sqrt(sum((mesh.nodes(:, 1:2) - c).^2, 2)));
end
mesh.nodes = (mesh.nodes - centre(1:nd)) / scale;
info = struct('centre', centre, 'scale', scale);
end
