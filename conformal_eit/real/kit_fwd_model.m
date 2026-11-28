function fmdl = kit_fwd_model(mesh, I, opts)
% Build an EIDORS forward model from a KIT4/KIT5 mesh and the injected
% current matrix I [L x K]. Measurements: all electrode potentials relative
% to their mean (the data columns sum to zero).
%   opts.extrude_height : for a 2D mesh, extrude to a 3D prism of this height (cm)
%   opts.n_layers       : number of element layers in the extrusion (default 2)
%   opts.z_contact      : contact impedance (default 0.01)
%   opts.elec_radius    : for meshes without electrode node lists, use surface
%                         nodes within this distance of opts.elec_centres
if nargin < 3, opts = struct; end
if ~isfield(opts, 'n_layers'),  opts.n_layers = 2; end
if ~isfield(opts, 'z_contact'), opts.z_contact = 0.01; end
nodes = mesh.nodes; elems = mesh.elements;
L = size(I, 1);
% electrode node lists
if isfield(opts, 'elec_centres')
    sn = mesh.surfaceNodes(:);
    enodes = cell(L, 1);
    for e = 1:L
        d = sqrt(sum((nodes(sn, :) - opts.elec_centres(e, :)).^2, 2));
        enodes{e} = sn(d <= opts.elec_radius);
        if numel(enodes{e}) < 3
            [~, o] = sort(d); enodes{e} = sn(o(1:3));
        end
    end
else
    enodes = cell(L, 1);
    for e = 1:L, enodes{e} = double(mesh.electrodes{e}(:)); end
end
if size(nodes, 2) == 2 && isfield(opts, 'extrude_height')
    [nodes, elems, enodes] = extrude_prism(nodes, elems, enodes, opts.extrude_height, opts.n_layers);
end
fmdl = eidors_obj('fwd_model', 'kit');
fmdl.nodes = nodes;
fmdl.elems = elems;
fmdl.boundary = find_boundary(elems);
fmdl.gnd_node = 1;
fmdl.solve = 'eidors_default'; fmdl.jacobian = 'eidors_default'; fmdl.system_mat = 'eidors_default';
for e = 1:L
    fmdl.electrode(e).nodes = enodes{e}(:)';
    fmdl.electrode(e).z_contact = opts.z_contact;
end
M = eye(L) - ones(L) / L;
for k = 1:size(I, 2)
    fmdl.stimulation(k).stim_pattern = I(:, k);
    fmdl.stimulation(k).meas_pattern = M;
end
fmdl.normalize_measurements = 0;
end

function [N3, E3, en3] = extrude_prism(N, E, en, H, nl)
% extrude a 2D triangle mesh into nl layers of prisms, each split into 3 tets
nn = size(N, 1); z = linspace(-H/2, H/2, nl + 1);
N3 = zeros(nn * (nl + 1), 3);
for l = 1:nl + 1, N3((l-1)*nn + (1:nn), :) = [N, z(l) * ones(nn, 1)]; end
E = sort(E, 2);                         % consistent vertex order avoids bad splits
E3 = zeros(3 * size(E, 1) * nl, 4); r = 0;
for l = 1:nl
    b = (l-1) * nn; t = l * nn;
    a1 = E(:,1); a2 = E(:,2); a3 = E(:,3);
    T = [ [a1+b a2+b a3+b a1+t]; [a2+b a3+b a1+t a2+t]; [a3+b a1+t a2+t a3+t] ];
    E3(r + (1:size(T,1)), :) = T; r = r + size(T,1);
end
en3 = cell(size(en));
for e = 1:numel(en)
    v = en{e}(:); en3{e} = [];
    for l = 1:nl + 1, en3{e} = [en3{e}; v + (l-1) * nn]; end
end
end
