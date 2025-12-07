
clear; clc; close all;

try
    % --- 1. Load Image ---
    [fileName, pathName] = uigetfile({'*.png;*.jpg;*.tif;*.bmp'}, 'Select Interferogram Image');
    if isequal(fileName,0), disp('User canceled.'); return; end
    I = im2double(rgb2gray(imread(fullfile(pathName,fileName))));

    % --- 1b. Interactive Crop ---
    disp('Select ROI and double-click. Press ENTER to skip cropping.');
    I2 = imcrop(I);
    if ~isempty(I2), I = I2; end
    [rows, cols] = size(I);

    % --- 2. Fourier Transform ---
    F = fftshift(fft2(I));
    magnitudeSpectrum = log(1+abs(F));

    % --- 3. Display ---
    hFig = figure('Name','Phase Extraction','NumberTitle','off','WindowState','maximized');
    subplot(2,3,1); imshow(I,[]); title('(a) Cropped Interferogram');
    subplot(2,3,2); imshow(magnitudeSpectrum,[]); title('(b) Fourier Transform');

    % --- 4. Interactive Mask Selection ---
    subplot(2,3,2);
    disp('Use zoom/pan to locate the sideband. Then draw a polygon mask.');
    zoom on; pan on;
    pause; % wait until user presses any key
    zoom off; pan off;
    disp('Now draw a polygon around ONE Fourier lobe (right-click to finish).');
    mask = roipoly;

    % --- 5. Apply Filter ---
    filtered_F = F .* mask;
    subplot(2,3,3); imshow(log(1+abs(filtered_F)),[]); title('(c) Filtered Spectrum');

    % --- 6. Inverse FFT ---
    ifft_result = ifft2(ifftshift(filtered_F));
    subplot(2,3,4); imshow(real(ifft_result),[]); title('(d) Reconstructed Signal');

    % --- 7. Carrier Removal ---
    props = regionprops(mask,'Centroid');
    centroid = props.Centroid;
    cx = floor(cols/2)+1; cy = floor(rows/2)+1;
    u0 = (centroid(1)-cx)/cols;
    v0 = (centroid(2)-cy)/rows;
    [X,Y] = meshgrid(1:cols,1:rows);
    carrier = exp(-1i*2*pi*(u0*X+v0*Y));
    signal_no_carrier = ifft_result .* carrier;

    % --- 8. Wrapped Phase ---
    wrapped_phase = angle(signal_no_carrier);
    subplot(2,3,5); imshow(wrapped_phase,[]); title('(e) Wrapped Phase'); colormap(gca,'gray'); colorbar;

    % --- 9. Goldstein Unwrapping ---
    disp('Unwrapping with Goldstein 2D...');
    unwrapped_phase = GoldsteinUnwrap2D(wrapped_phase);

    subplot(2,3,6); imshow(unwrapped_phase,[]); 
    title('(f) Final Unwrapped Phase'); colormap(gca,flipud(gray)); colorbar;

    disp('Processing complete.');

catch ME
    errordlg(['Error: ' ME.message],'Script Error');
end

%% ---------------- Helper Function ----------------
function IM_unwrapped = GoldsteinUnwrap2D(wrapped_phase)
    mask = ones(size(wrapped_phase));
    residue = PhaseResidues(wrapped_phase, mask);
    branch_cuts = BranchCuts(residue, 4, mask);
    IM_unwrapped = FloodFill(wrapped_phase, branch_cuts, mask);
end

function residue = PhaseResidues(phi, mask)
    [rows,cols] = size(phi);
    residue = zeros(rows,cols);
    for y=1:rows-1
        for x=1:cols-1
            if mask(y,x)&&mask(y+1,x)&&mask(y,x+1)&&mask(y+1,x+1)
                s = wrapToPi(phi(y,x+1)-phi(y,x)) + ...
                    wrapToPi(phi(y+1,x+1)-phi(y,x+1)) + ...
                    wrapToPi(phi(y+1,x)-phi(y+1,x+1)) + ...
                    wrapToPi(phi(y,x)-phi(y+1,x));
                residue(y,x) = round(s/(2*pi));
            end
        end
    end
end

function branch_cuts = BranchCuts(residue, max_r, mask)
    [rows,cols] = size(residue);
    branch_cuts = false(rows,cols);
    [py,px] = find(residue==1); 
    [ny,nx] = find(residue==-1); 
    for k=1:numel(px)
        pos = [py(k), px(k)];
        d2 = (ny-pos(1)).^2 + (nx-pos(2)).^2;
        [dmin,idx] = min(d2);
        if dmin <= max_r^2
            neg = [ny(idx), nx(idx)];
            line_idx = round(bresenham(pos(2),pos(1),neg(2),neg(1)));
            for i=1:size(line_idx,1)
                branch_cuts(line_idx(i,2), line_idx(i,1)) = true;
            end
        end
    end
    branch_cuts = branch_cuts & mask;
end

function unwrapped = FloodFill(phi, branch_cuts, mask)
    [rows,cols] = size(phi);
    unwrapped = nan(rows,cols);
    visited = false(rows,cols);
    q = java.util.LinkedList();
    start = [round(rows/2), round(cols/2)];
    unwrapped(start(1),start(2)) = phi(start(1),start(2));
    visited(start(1),start(2)) = true;
    q.add(start);
    while ~q.isEmpty()
        p = q.remove();
        y = p(1); x = p(2);
        neighbors = [0 1;1 0;0 -1;-1 0];
        for k=1:4
            ny=y+neighbors(k,1); nx=x+neighbors(k,2);
            if ny>=1 && ny<=rows && nx>=1 && nx<=cols && mask(ny,nx) && ~visited(ny,nx) && ~branch_cuts(ny,nx)
                diff = wrapToPi(phi(ny,nx)-phi(y,x));
                unwrapped(ny,nx) = unwrapped(y,x)+diff;
                visited(ny,nx) = true;
                q.add([ny,nx]);
            end
        end
    end
    unwrapped(~mask) = NaN;
end

function pts = bresenham(x1,y1,x2,y2)
    dx = abs(x2-x1); sx = sign(x2-x1);
    dy = -abs(y2-y1); sy = sign(y2-y1);
    err = dx+dy; x=x1; y=y1; pts=[];
    while true
        pts=[pts; x,y];
        if x==x2 && y==y2, break; end
        e2=2*err;
        if e2>=dy, err=err+dy; x=x+sx; end
        if e2<=dx, err=err+dx; y=y+sy; end
    end
end
