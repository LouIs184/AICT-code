function js_fpj_output = XuPropagationSimuScale(s_jsonc)
%s_jsonc = 'config_fpj.jsonc';




%fpj
js_fpj = XuReadJsonc(s_jsonc);
useGpu = strcmp(getenv('TM_FRESNEL_GPU'),'1');
if useGpu
    assert(gpuDeviceCount('available') > 0, ...
        'TM_FRESNEL_GPU requires a CUDA device and Parallel Computing Toolbox.');
end
MgMkdir(js_fpj.OutputDir,1);
%define the detector dimension after the upsampling process
js_fpj.DetectorElementWidth = js_fpj.DetectorElementWidth/js_fpj.Upsampling;
js_fpj.DetectorElementHeight = js_fpj.DetectorElementHeight/js_fpj.Upsampling;
js_fpj.DetectorElementCountHorizontal = js_fpj.DetectorElementCountHorizontal*js_fpj.Upsampling;
js_fpj.DetectorElementCountVertical = js_fpj.DetectorElementCountVertical*js_fpj.Upsampling;
XuStructToJsonc('config_fpj_temp.jsonc',js_fpj);
XuFpjFromTaichi('config_fpj_temp.jsonc',"v3");
delete 'config_fpj_temp.jsonc'

%define variable names related to the detector
dect_pixel_size = js_fpj.DetectorElementWidth;
dect_dimension_u = js_fpj.DetectorElementCountHorizontal;
dect_dimension_v = js_fpj.DetectorElementCountVertical;
dect_coverage = dect_dimension_u * dect_pixel_size;

%define geometry
source_isocenter_dis = js_fpj.SourceIsocenterDistance;
source_dect_dis = js_fpj.SourceDetectorDistance;
magnification = source_dect_dis/source_isocenter_dis;

%calculate propagation distances
z_1 = source_isocenter_dis; z_2 = source_dect_dis - source_isocenter_dis;
z_eff = z_1*z_2 / (z_2 + z_1);

if isfield(js_fpj,'FocalSpotSize')
    focal_spot_size = js_fpj.FocalSpotSize;
    focal_spot_size_in_pixels = round(focal_spot_size * z_2 / z_1 /js_fpj.DetectorElementWidth);
    if focal_spot_size_in_pixels>1
        focal_spot_kernel = ones(focal_spot_size_in_pixels)/focal_spot_size_in_pixels^2;
    end
else
    focal_spot_size = 0.0001;
end

%read sinogram

input_files = strrep(js_fpj.InputFiles,'.*','*');
output_files = strrep(input_files,js_fpj.OutputFileReplace{1},js_fpj.OutputFileReplace{2});
output_folder_new = [js_fpj.OutputDir '/phase_simu' ];
MgMkdir(output_folder_new,1);
D_output_files = dir([js_fpj.OutputDir '/' output_files]);

num_materials = length(D_output_files);
if isfield(js_fpj,'MaterialProjectionPrefixes')
    prefixes = string(js_fpj.MaterialProjectionPrefixes);
    assert(numel(prefixes) == num_materials && numel(unique(prefixes)) == num_materials, ...
        'MaterialProjectionPrefixes must identify each material projection exactly once.');
    filenames = string({D_output_files.name});
    order = zeros(1,num_materials);
    for material = 1:num_materials
        matches = find(filenames == prefixes(material) + ".raw" | ...
            startsWith(filenames,prefixes(material) + "_"));
        assert(isscalar(matches),'Expected one projection matching %s.',prefixes(material));
        order(material) = matches;
    end
    assert(numel(unique(order)) == num_materials,'Material projection prefixes overlap.');
    D_output_files = D_output_files(order);
end


if ~useGpu && strcmp(js_fpj.OutputFileForm,'post_log_images')
    L_4D = zeros([dect_dimension_u dect_dimension_v js_fpj.Views num_materials]);
    for idx = 1:num_materials
        L_4D(:,:,:,idx) = XuReadRaw([D_output_files(idx).folder '/' D_output_files(idx).name],[dect_dimension_u dect_dimension_v js_fpj.Views]);
    end
end

%define properties related to x-ray
spec_simu = importdata(js_fpj.SpectrumFile);
en_simu = spec_simu(:,1); % keV
spec_simu = spec_simu(:,2);
spec_simu = spec_simu/sum(spec_simu);
lambda = 1.24 ./ en_simu *1e-6; % in mm

%define materials
if length(js_fpj.MaterialName) ~=num_materials
    error('Number of materials is not consistent!');
end
mu_phase_half = zeros(length(en_simu),num_materials);
mu_half = zeros(length(en_simu),num_materials);

for idx = 1:num_materials
    mu_phase_half(:,idx)= 2*pi./lambda .* XuGetDelta(char(js_fpj.MaterialName(idx)),en_simu,js_fpj.MaterialDensity(idx));
    mu_half(:,idx)= XuGetAtten(char(js_fpj.MaterialName(idx)),js_fpj.MaterialDensity(idx),en_simu)/10/2;
end

if isfield(js_fpj,'KappaIdx')
    kappa = mu_phase_half(:,js_fpj.KappaIdx)./ mu_half(:,js_fpj.KappaIdx);% delta/beta
else
    js_fpj.KappaIdx = 1;
    kappa = mu_phase_half(:,1)./ mu_half(:,1);% delta/beta
end
fprintf(['Using Kappa value of ' char(js_fpj.MaterialName(js_fpj.KappaIdx)) ' for initial phase retrival! \n'])

%define detector type
if isfield(js_fpj,'DetectorType')
    if js_fpj.DetectorType ~= 1 && js_fpj.DetectorType ~= 2
        error('Detector type can only be 1 (PCD) or 2 (EID)!')
    end
else
    js_fpj.DetectorType = 1;
end

%f = 1/lambda; k = f * 2 * pi;

discrete_Fresnel_number =  ((dect_pixel_size*js_fpj.Upsampling*z_1/(z_1+z_2))^2 + (focal_spot_size*z_2/(z_1+z_2))^2) / (z_eff * mean(lambda))

%dose_reduction = 1+mean(kappa)/discrete_Fresnel_number;

%vector of x and y after upsampling
vec_x = ((1:dect_dimension_u) - (1+dect_dimension_u)/2) * dect_pixel_size/magnification;
vec_y = ((1:dect_dimension_v) - (1+dect_dimension_v)/2) * dect_pixel_size/magnification;

%vector of x and y before upsampling
vec_x_rescale = ((1:(dect_dimension_u/js_fpj.Upsampling)) - (1+(dect_dimension_u/js_fpj.Upsampling))/2) * dect_pixel_size*js_fpj.Upsampling/magnification;
vec_y_rescale = ((1:(dect_dimension_v/js_fpj.Upsampling)) - (1+(dect_dimension_v/js_fpj.Upsampling))/2) * dect_pixel_size*js_fpj.Upsampling/magnification;

if useGpu
    weights = spec_simu;
    if js_fpj.DetectorType == 2
        weights = weights.*en_simu;
    end
    kernel = [];
    if isfield(js_fpj,'FocalSpotSize') && focal_spot_size_in_pixels > 1
        kernel = focal_spot_kernel;
    end
    gpuView = XuGpuFresnelViews(D_output_files,vec_x,vec_y,z_eff,lambda, ...
        mu_half,mu_phase_half,weights,js_fpj.Upsampling,kernel);
end

p = MgCmdLineProgressBar('Processing view idx: ');
for view_idx = 1:js_fpj.Views
    p.print(view_idx,js_fpj.Views);
    if useGpu
        [amplitude_z, amplitude_z_0] = gpuView(view_idx);
    else
        amplitude_z_0 = zeros(size(L_4D(:,:,view_idx,1)));
        amplitude_z = zeros(size(L_4D(:,:,view_idx,1)));
        for energy_idx = 1:length(en_simu)
            img_z_0 = ones(size(L_4D(:,:,view_idx,1)));
            for idx = 1:num_materials
                img_z_0 = img_z_0.* exp(-L_4D(:,:,view_idx,idx)*mu_half(energy_idx,idx)- 1i*L_4D(:,:,view_idx,idx)*mu_phase_half(energy_idx,idx));
            end

            %obtain vec_fx and vec_fy
            if view_idx == 1 && energy_idx == 1
                [img_z_0_fft, vec_fx, vec_fy]= Xufft2Ver2(img_z_0, vec_x, vec_y, 1);
                [vec_fy_m, vec_fx_m] = meshgrid(vec_fy, vec_fx);
            end

            img_z= XuFresnelPropagation2D(img_z_0, vec_x, vec_y, z_eff, lambda(energy_idx));

            if js_fpj.DetectorType == 1
                amplitude_z = amplitude_z + spec_simu(energy_idx)*img_z.*conj(img_z);
                amplitude_z_0 = amplitude_z_0 + spec_simu(energy_idx)* img_z_0.*conj(img_z_0);
            elseif js_fpj.DetectorType == 2
                amplitude_z = amplitude_z + spec_simu(energy_idx)*en_simu(energy_idx)*img_z.*conj(img_z);
                amplitude_z_0 = amplitude_z_0 + spec_simu(energy_idx)*en_simu(energy_idx)* img_z_0.*conj(img_z_0);
            end

        end

        %normalization
        if js_fpj.DetectorType == 1
            amplitude_z = amplitude_z./ sum(spec_simu);
            amplitude_z_0 = amplitude_z_0./ sum(spec_simu);
        elseif js_fpj.DetectorType == 2
            amplitude_z = amplitude_z./ sum(spec_simu.*en_simu);
            amplitude_z_0 = amplitude_z_0./ sum(spec_simu.*en_simu);
        end

        if isfield(js_fpj,'FocalSpotSize') && focal_spot_size_in_pixels>1
            amplitude_z = 1+ conv2(amplitude_z-1,focal_spot_kernel,'same');%focal spot blur
        end
        %re-scale back
        amplitude_z = imresize(amplitude_z,1/js_fpj.Upsampling,'box');
        amplitude_z_0 = imresize(amplitude_z_0,1/js_fpj.Upsampling,'box');

    end

    if view_idx==1
        [amplitude_z_fft, vec_fx_rescale, vec_fy_rescale]= Xufft2Ver2(amplitude_z, vec_x_rescale, vec_y_rescale, 1);
        [vec_fy_rescale_m, vec_fx_rescale_m] = meshgrid(vec_fy_rescale, vec_fx_rescale);
    end
    if isfield(js_fpj,'PropagationPhotonNumber')
        amplitude_z_0 = exp(-XuGenSgmNoisyGauss(-log(amplitude_z_0), js_fpj.PropagationPhotonNumber)); %add noise to amplitude image
        amplitude_z = exp(-XuGenSgmNoisyGauss(-log(amplitude_z), js_fpj.PropagationPhotonNumber)); %add noise to amplitude image
    end
    if view_idx==1
        smo_filter = zeros(size(vec_fx_rescale_m));
        for energy_idx = 1:length(en_simu)
            if js_fpj.DetectorType == 1
                smo_filter = smo_filter + ...
                    spec_simu(energy_idx)./(1+z_eff*lambda(energy_idx)* kappa(energy_idx)* pi * (vec_fx_rescale_m.^2 + vec_fy_rescale_m.^2));
            elseif js_fpj.DetectorType == 2
                smo_filter = smo_filter + ...
                    spec_simu(energy_idx)*en_simu(energy_idx)./(1+z_eff*lambda(energy_idx)* kappa(energy_idx)* pi * (vec_fx_rescale_m.^2 + vec_fy_rescale_m.^2));
            end
        end
        if js_fpj.DetectorType == 1
            smo_filter = smo_filter/sum(spec_simu);
        elseif js_fpj.DetectorType == 2
            smo_filter = smo_filter/sum(spec_simu.*en_simu);
        end
    end

    phase_retrived = -log(1+Xufft2Ver2(Xufft2Ver2(amplitude_z-1,vec_x_rescale,vec_y_rescale,1).*smo_filter,vec_fx_rescale,vec_fy_rescale,0));

    if isfield(js_fpj,'OutputFileFormat')
        ;
    else
        js_fpj.OutputFileFormat = 'raw';
    end

    if strcmp(js_fpj.OutputFileFormat,'raw')
        if view_idx == 1
            XuWriteRaw([output_folder_new '/proj_pbi.raw'],-real(log(amplitude_z)));
            XuWriteRaw([output_folder_new '/proj_phase.raw'],real(phase_retrived));
            XuWriteRaw([output_folder_new '/proj_no_pbi.raw'],-real(log(amplitude_z_0)));
        else
            XuAddRaw([output_folder_new '/proj_pbi.raw'],-log(real(amplitude_z)));
            XuAddRaw([output_folder_new '/proj_phase.raw'],real(phase_retrived));
            XuAddRaw([output_folder_new '/proj_no_pbi.raw'],-log(real(amplitude_z_0)));
        end
    elseif strcmp(js_fpj.OutputFileFormat,'tif')
        temp_data = -log(real(amplitude_z));
        window = [min(temp_data(:)), max(temp_data(:))];
        if view_idx == 1
            MgWriteTiff([output_folder_new '/proj_pbi.tif'],-real(log(amplitude_z))');
            MgWriteTiff([output_folder_new '/proj_phase.tif'],real(phase_retrived)');
            MgWriteTiff([output_folder_new '/proj_no_pbi.tif'],-real(log(amplitude_z_0))');
        else
            MgWriteTiff([output_folder_new '/proj_pbi.tif'],-log(real(amplitude_z))',window,'single','a');
            MgWriteTiff([output_folder_new '/proj_phase.tif'],real(phase_retrived)',window,'single','a');
            MgWriteTiff([output_folder_new '/proj_no_pbi.tif'],-log(real(amplitude_z_0))',window,'single','a');
        end
    end

end
fprintf(['Output files are saved to folder: ' output_folder_new, ' !\n'])
fprintf(['Dimension is %d x %d x %d. \n'],[dect_dimension_u/js_fpj.Upsampling dect_dimension_v/js_fpj.Upsampling js_fpj.Views]);
%fprintf('Finished!\n');
js_fpj_output.OutputFolder = output_folder_new;
