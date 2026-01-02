clc;
clear all;
close all; 

addpath D:\Lab_Data_Akalanka\10_14_2025\cmap-master\cmap-master;

load('PIVlab_experiment_128.mat')


cm = weather;

% Sample grid
%[x, y] = meshgrid(linspace(-2, 2, 50), linspace(-2, 2, 50));

% Define velocity components (example: circular flow)
u = u_original*(10^6);
v = v_original*(10^6);
x = x*(10^6); % um
y = y*(10^6); % um

%take only an interior portion of it
u = u(2:end-1,2:end-1);
v = v(2:end-1,2:end-1);
x = x(2:end-1,2:end-1);
y = y(2:end-1,2:end-1);



% Compute magnitude of velocity for heat map
velocity_magnitude = sqrt(u.^2 + v.^2);

velocity_magnitude = velocity_magnitude/max(max(velocity_magnitude));

% Plot heat map
%figure;
imagesc(x(:),y(:),velocity_magnitude,'Interpolation','bilinear'); % Heat map
% Overlay vector field

skip=2
axis image;                     % Correct axis orientation
hcb = colorbar;    
hcb.FontSize = 32;                 % Show color scale
%title('Mean of V_{x} Confined Channel');
xlabel('X \mum');
ylabel('Y \mum');
xlim([min(min(x)),max(max(x))])
ylim([min(min(y)),max(max(y))])
colormap(magma);
clim([min(min(velocity_magnitude)),max(max(velocity_magnitude))])
hold on;
quiver(x(1:skip:end,1:skip:end ), y(1:skip:end,1:skip:end), v(1:skip:end,1:skip:end), u(1:skip:end,1:skip:end),1.5, 'white','linewidth',1.0,'AutoScaleFactor',0.8);    % 'k' for black arrows
hold off;
%set(gca,'YTick',[],'XTick',[]);
set(gca,'fontsize',16);

%writematrix(v,'exp_v')
%writematrix(u, 'exp_u')
%writematrix(x,'exp_x')
%writematrix(y,'exp_y')

%%

clear all;
close all;
clc;


load('PIVlab_sims_fov350.mat')
fontsize(gcf, 20, "points")


cm = weather;

% Sample grid
%[x, y] = meshgrid(linspace(-2, 2, 50), linspace(-2, 2, 50));

% Define velocity components (example: circular flow)
u = u_original*(10^6);
v = v_original*(10^6);
x = x*(10^6); % um
y = y*(10^6); % um

%take only an interior portion of it
u = u(2:end-1,2:end-1);
v = v(2:end-1,2:end-1);
x = x(2:end-1,2:end-1);
y = y(2:end-1,2:end-1);



% Compute magnitude of velocity for heat map
velocity_magnitude = sqrt(u.^2 + v.^2);

velocity_magnitude = velocity_magnitude/max(max(velocity_magnitude));


% Plot heat map
figure;
imagesc(x(:),y(:),velocity_magnitude,'Interpolation','bilinear'); % Heat map
% Overlay vector field

skip=2
axis image;                     % Correct axis orientation
hcb = colorbar;    
hcb.FontSize = 32;
 % Show color scale
%title('Mean of V_{x} Unconfined Channel');
xlabel('X \mum');
ylabel('Y \mum');
xlim([min(min(x)),max(max(x))])
ylim([min(min(y)),max(max(y))])
colormap(magma);
clim([min(min(velocity_magnitude)),max(max(velocity_magnitude))])
hold on;
quiver(x(1:skip:end,1:skip:end ), y(1:skip:end,1:skip:end), u(1:skip:end,1:skip:end), v(1:skip:end,1:skip:end),1.0, 'white','linewidth',1.0,'AutoScaleFactor',0.8);     % 'k' for black arrows
hold off;
%set(gca,'YTick',[],'XTick',[]);
set(gca,'fontsize',16);

writematrix(v,'sims_v_fov350')
writematrix(u, 'sims_u_fov350')
writematrix(x,'sims_x_fov350')%
writematrix(y,'sims_y_fov350')