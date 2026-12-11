function simulateView = XuGpuFresnelViews(files, x, y, z, lambda, mu, muPhase, weights, upsampling, focalKernel)
% Keep one high-resolution view on the GPU at a time.
nx = numel(x);
ny = numel(y);
dx = x(2) - x(1);
dy = y(2) - y(1);
fx0 = (1 - nx)/2/(nx*dx);
fy0 = (1 - ny)/2/(ny*dy);
fx = (1/nx/dx*(0:nx-1) + fx0).';
fy = 1/ny/dy*(0:ny-1) + fy0;
% The forward post-factor and inverse pre-factor cancel up to a
% constant unit phase, which disappears when taking intensity.
modX = gpuArray(exp(-1i*2*pi*(0:nx-1)'*dx*fx0));
modY = gpuArray(exp(-1i*2*pi*(0:ny-1)*dy*fy0));
fx2 = gpuArray(fx.^2);
fy2 = gpuArray(fy.^2);
kernel = [];
if isscalar(lambda)
    kernel = makeKernel(lambda);
end
readers = cell(1,numel(files));
fids = zeros(size(readers));
for material = 1:numel(files)
    path = fullfile(files(material).folder,files(material).name);
    fid = fopen(path,'r','ieee-le');
    assert(fid ~= -1, 'Cannot open projection file: %s',path);
    readers{material} = onCleanup(@() fclose(fid));
    fids(material) = fid;
end
if ~isempty(focalKernel)
    focalKernel = gpuArray(focalKernel);
end
simulateView = @propagate;

    function value = makeKernel(wavelength)
        value = exp(2*pi*1i*z*sqrt(1/wavelength^2-fx2-fy2));
    end

    function [withPhase, withoutPhase] = propagate(view)
        % Retain file cleanup objects for the lifetime of the view reader.
        projections = cell(size(readers));
        for materialIdx = 1:numel(readers)
            fidCurrent = fids(materialIdx);
            offset = (view-1)*nx*ny*4;
            assert(fseek(fidCurrent,offset,'bof') == 0, 'Cannot seek to projection view %d.',view);
            [data, count] = fread(fidCurrent,[nx ny],'single=>double');
            assert(count == nx*ny, 'Incomplete projection view %d, material %d.',view,materialIdx);
            projections{materialIdx} = gpuArray(data);
        end
        intensity = zeros(nx,ny,'gpuArray');
        intensity0 = zeros(nx,ny,'gpuArray');
        for energy = 1:numel(lambda)
            wave = ones(nx,ny,'gpuArray');
            for materialIdx = 1:numel(projections)
                thickness = projections{materialIdx};
                wave = wave.*exp(-thickness*mu(energy,materialIdx) ...
                    - 1i*thickness*muPhase(energy,materialIdx));
            end
            transfer = kernel;
            if isempty(transfer)
                transfer = makeKernel(lambda(energy));
            end
            propagated = ifft2(fft2(wave.*modX.*modY).*transfer);
            intensity = intensity + weights(energy)*real(propagated.*conj(propagated));
            intensity0 = intensity0 + weights(energy)*real(wave.*conj(wave));
        end
        intensity = intensity/sum(weights);
        intensity0 = intensity0/sum(weights);
        if ~isempty(focalKernel)
            intensity = 1 + conv2(intensity-1,focalKernel,'same');
        end
        withPhase = downsample(intensity);
        withoutPhase = downsample(intensity0);
    end

    function image = downsample(intensity)
        blocks = reshape(intensity,upsampling,nx/upsampling,upsampling,ny/upsampling);
        image = gather(reshape(mean(mean(blocks,1),3),nx/upsampling,ny/upsampling));
    end
end
