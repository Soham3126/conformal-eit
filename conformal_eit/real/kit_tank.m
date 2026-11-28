function T = kit_tank(name, k, root)
% KIT_TANK  Models, measurement list and geometry of one KIT4/KIT5 tank.
%   name : 'cyl' | 'chest' | 'head'
% Coordinates are normalised (tank centred, largest x-y radius 1), so the
% fitted voltage scale absorbs geometry units; conductivity is relative to the
% background (homogeneous model sigma = 1).
s = k.(name); D = fullfile(root, k.dir, s.sub, 'Data');
T = struct('name', name, 'sub', s.sub);
M = kit_load_mesh(fullfile(D, s.mesh));
[M, info] = kit_normalise_mesh(M);
T.scale = info.scale; T.centre = info.centre;
% measurement files: reference (NoInc) and inclusion files of each setup
f = dir(fullfile(D, '*.mat')); f = {f.name};
f = f(~startsWith(f, 'mesh_') & ~startsWith(f, 'J_'));
[~, I] = kit_read_data(fullfile(D, f{1}));
T.I = I;
o = struct('z_contact', k.z_contact / T.scale);
switch name
    case {'cyl', 'chest'}
        o.extrude_height = s.height / T.scale; o.n_layers = 1;
        T.fm_rec = kit_fwd_model(M, I, o);
        Mf = kit_refine2d(M); o.n_layers = 2;
        T.fm_sim = kit_fwd_model(Mf, I, o);
        b = M.nodes(double(M.surfaceNodes), :);
    case 'head'
        el = zeros(numel(M.electrodes), 3);
        for e = 1:numel(M.electrodes), el(e, :) = mean(M.nodes(double(M.electrodes{e}), :), 1); end
        T.fm_sim = kit_fwd_model(M, I, o);
        R = kit_load_mesh(fullfile(D, s.mesh_rec));
        R.nodes = (R.nodes - info.centre) / info.scale;
        o.elec_centres = el; o.elec_radius = 1.6 * s.elec_radius / T.scale;
        T.fm_rec = kit_fwd_model(R, I, o);
        z0 = s.plane / T.scale; nb = M.nodes(double(M.surfaceNodes), :);
        b = nb(abs(nb(:, 3) - z0) < 0.05, 1:2);           % outline near the image plane
end
ang = atan2(b(:, 2), b(:, 1)); [~, o2] = sort(ang); T.outline = b(o2, 1:2);
% pair each inclusion file with the reference of the same setup and repeat
T.files = {}; T.refs = {};
for i = 1:numel(f)
    if has_str(f{i}, 'NoInc'), continue; end
    tok = regexp(f{i}, '^\d+o(\d+)_', 'tokens', 'once'); grp = tok{1};
    rep = regexp(f{i}, '_\d(?=\.mat$)', 'match', 'once');      % '_1', '_2' or ''
    switch name
        case 'cyl',  refpat = '1o0_';
        case 'chest', refpat = '2o0_';
        case 'head', refpat = sprintf('3o%s0_', grp(1));
    end
    if strcmp(name, 'head') && has_str(f{i}, 'Skull'), refpat = sprintf('3o%s3_', grp(1)); end
    cand = f(startsWith(f, refpat) & cellfun(@(q) has_str(q, 'NoInc'), f));
    if numel(cand) > 1 && ~isempty(rep), cand = cand(endsWith(cand, [rep '.mat'])); end
    T.files{end + 1} = f{i}; T.refs{end + 1} = cand{1};
end
T.dir = D;
end

function t = has_str(s, pat)
% true if string s contains pat (works in MATLAB and Octave)
t = ~isempty(strfind(s, pat));
end
