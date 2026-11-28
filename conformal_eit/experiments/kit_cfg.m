function k = kit_cfg(quick)
% KIT_CFG  Settings for the KIT4/KIT5 experiment (exp8_kit_real.m).
if nargin < 1, quick = false; end
k.dir      = fullfile('data', 'kit_download');      % unzipped Zenodo archives
k.N_sim    = 400;                                   % simulated calibration phantoms per tank
if quick, k.N_sim = 60; end
k.seed     = 2026 + 800;
k.z_contact = 0.01;                                 % contact impedance (cm units), fitted to water data
% agar tanks: vertically uniform, extruded to 3D prisms of the electrode height
k.cyl   = struct('sub', 'AgarCylinderPhantom', 'mesh', 'mesh_AgarCylinderPhantom_2D_forward_2815.mat', ...
                 'height', 7.0, 'bg', 1.35);
k.chest = struct('sub', 'AgarChestPhantom', 'mesh', 'mesh_AgarChestPhantom_2D_forward_4559.mat', ...
                 'height', 5.1, 'bg', 1.35);
k.head  = struct('sub', 'HeadPhantom', 'mesh', 'mesh_HeadPhantom_3D_forward_41626.mat', ...
                 'mesh_rec', 'mesh_HeadPhantom_3D_inverse_8848.mat', 'bg', 4.00, ...
                 'elec_radius', 0.5, 'plane', 0.0, 'incl_height', 5.4);
% simulated agar targets: 1-3 ellipses, relative change (sigma - bg)/bg
k.agar_n_max    = 3;
k.agar_axes     = [0.12 0.45];          % semi-axes, normalised units (tank radius 1)
k.agar_rel_pos  = [0.8 1.6];            % conductive agar (real: +1.26, +1.39)
k.agar_rel_neg  = [-0.7 -0.4];          % resistive agar (real: -0.50, -0.55)
% simulated head targets: one vertical cylinder of radius 1.5-2 cm (the data sheet's
% 3.0/4.0 cm are diameters, as the photographs show)
k.head_radius   = [1.5 2.0];            % cm
k.head_rel      = [0.10 0.30];          % real: +0.175
end
