function generate_train_neck(head, smoke)
% Fresh FPJ and propagation, paired extended-FOV control and axial shift.
if nargin<2,smoke=false;end
root='/home/zhujingping/AICT-code/runs/NeckUNet39';
addpath(genpath('/home/zhujingping/env/matlab_functions'));
addpath(genpath('/home/zhujingping/env/mango_matlab-master'));
addpath(fullfile(root,'code','gpu'),'-begin');
setenv('TM_FRESNEL_GPU','1');
cfg0=XuReadJsonc(sprintf('/home/zhujingping/env/simulation_varNF_18heads/%02d/dose_1e8/config.jsonc',head));
assert(cfg0.Views==500 && cfg0.Upsampling==8);totalViews=cfg0.Views;
cfg0.SpectrumFile='/home/zhujingping/env/scripts/spectrum_mono_50.txt';
cfg0.DetectorElementCountVertical=600;
cfg0.DetectorOffsetVertical=0;
cfg0.InputDir=fullfile(root,'phantoms',sprintf('%02d',head));
cfg0.ImageDimensionZ=cfg0.ImageDimensionZ+70;
cfg0.ImageCenterZ=-35*cfg0.VoxelHeight;
delta=0;
mag=cfg0.SourceDetectorDistance/cfg0.SourceIsocenterDistance;
assert((cfg0.ImageDimensionZ-1)/2*cfg0.VoxelHeight+abs(cfg0.ImageCenterZ) < 300*cfg0.DetectorElementHeight/mag);
if smoke,base=fullfile(root,'smoke',sprintf('%02d',head));chunkSize=2;starts=0;
else,base=fullfile(root,'data',sprintf('%02d',head));chunkSize=20;starts=0:chunkSize:totalViews-1;end
for mode={'neck70'}
 name=mode{1};rng(20261208+head,'twister');
 for offset=starts
  work=fullfile(base,name,sprintf('chunk%03d',offset));
  if isfile(fullfile(work,'DONE')) && contains(fileread(fullfile(work,'DONE')),sprintf('views=%d',chunkSize))
   fprintf('SKIP %s\n',work);continue;
  end
  if ~isfolder(work),mkdir(work);end
  cd(work);cfg=cfg0;cfg.Views=min(chunkSize,totalViews-offset);
  cfg.TotalScanAngle=360*cfg.Views/totalViews;
  cfg.ImageRotation=cfg0.ImageRotation+360*offset/totalViews;
  % ImageCenterZ compensates prepended slices; original anatomy stays fixed.
  cfg.OutputDir=fullfile(work,'fpj');
  fid=fopen('config.jsonc','w');assert(fid>=0);fprintf(fid,'%s',jsonencode(cfg));fclose(fid);
  fprintf('CHUNK_START head=%d mode=%s offset=%d views=%d z=%.8f\n',head,name,offset,cfg.Views,cfg.ImageCenterZ);
  reset(gpuDevice); % Release previous chunk's MATLAB FFT cache before FPJ.
  XuPropagationSimuScaleSKDBench('config.jsonc');
  phase=fullfile(cfg.OutputDir,'phase_simu');
  fields={'proj_pbi_fs_dec_blur_phase','proj_no_pbi','proj_pbi_fs_dec_blur','proj_pbi'};
  for k=1:numel(fields)
   src=fullfile(phase,[fields{k} '.raw']);a=XuReadRaw(src,[500,600,cfg.Views]);
   assert(all(isfinite(a(:))));
   % MATLAB x-fast order becomes Python [view,y,x]; symmetric central crop.
   XuWriteRaw(fullfile(work,[fields{k} '_crop.raw']),single(a(3:498,173:428,:)));
  end
  % Only task-created native material intermediates, inside this chunk folder.
  native=dir(fullfile(cfg.OutputDir,'proj_length_*.raw'));
  for k=1:numel(native),delete(fullfile(native(k).folder,native(k).name));end
  fid=fopen(fullfile(work,'DONE'),'w');fprintf(fid,'head=%d mode=%s offset=%d views=%d\n',head,name,offset,cfg.Views);fclose(fid);
  fprintf('CHUNK_DONE head=%d mode=%s completed=%d/500\n',head,name,offset+cfg.Views);
 end
end
fprintf('HEAD_DONE %d smoke=%d\n',head,smoke);
end
