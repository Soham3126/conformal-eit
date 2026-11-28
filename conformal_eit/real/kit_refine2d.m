function mesh = kit_refine2d(mesh)
% Split every triangle of a 2D mesh into four (new nodes at edge midpoints).
% Electrode node lists gain the midpoints of edges with both ends on the electrode.
N = mesh.nodes; E = double(mesh.elements); nn = size(N, 1);
ed = sort([E(:, [1 2]); E(:, [2 3]); E(:, [3 1])], 2);
[ue, ~, ic] = unique(ed, 'rows');
mid = nn + (1:size(ue, 1))';
N = [N; (N(ue(:, 1), :) + N(ue(:, 2), :)) / 2];
ne = size(E, 1);
m12 = mid(ic(1:ne)); m23 = mid(ic(ne + (1:ne))); m31 = mid(ic(2 * ne + (1:ne)));
E2 = [E(:, 1) m12 m31; m12 E(:, 2) m23; m31 m23 E(:, 3); m12 m23 m31];
el = mesh.electrodes;
for e = 1:numel(el)
    en = double(el{e}(:));
    on = all(ismember(ue, en), 2);
    el{e} = [en; mid(on)];
end
mesh.nodes = N; mesh.elements = E2; mesh.electrodes = el;
end
