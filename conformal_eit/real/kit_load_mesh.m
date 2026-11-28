function mesh = kit_load_mesh(fname)
% Load a KIT4/KIT5 mesh file (struct 'mesh' with nodes, elements, electrodes, ...)
S = load(fname);
mesh = S.mesh;
end
