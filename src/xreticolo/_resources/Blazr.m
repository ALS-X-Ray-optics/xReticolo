classdef Blazr < handle
    % BLAZR Grating monochromator tool
    
    % The software is provided "as is",
    % without warranty of any kind, express or implied
    % A Wojdyla, ALS/ALS-U, LBNL
    % awojdyla@lbl.gov
    % May 2019
    
    % Download RETICOLO v7 or v8
    %
    % (previous) https://www.lp2n.institutoptique.fr/Membres-Services/Responsables-d-equipe/LALANNE-Philippe
    % https://www.lp2n.institutoptique.fr/light-complex-nanostructures
    
    properties (Constant)
        c   = 299792458         % speed of light [m/s]
        h   = 6.62607015e-34    % Planck constant [J.s] (exact, SI 2019)
        eV  = 1.602176634e-19   % elementary charge x 1 V [J] (exact, SI 2019)
        Ag  = 6.02214076e23     % Avogadro number [mol-1] (exact, SI 2019)
        deg = 180/pi            % degree/rad conversion
        sigma_fhwm = 1/(2*sqrt(2*log(2))); % gaussian fwhm to variance
        in_m = 25.4e-3          % inch to meter conversion
    end
    
    
    methods(Static)
        
        % material optical constants
        function set_material(name, E_eV, n_real, n_imag)
            % SET_MATERIAL Register the index table of a material.
            %
            %   Blazr.set_material(name, E_eV, n_real, n_imag)
            %
            % n = n_real + 1i*n_imag is the x-ray index 1 - delta - 1i*beta
            % tabulated at photon energies E_eV. xreticolo computes it (Henke
            % tables, via periodictable) and registers it automatically.
            %
            % See also Blazr.material_index
            tab.E_eV = E_eV(:);
            tab.n_c = n_real(:) + 1i*n_imag(:);
            Blazr.material_registry('set', name, tab);
        end

        function n = material_index(material, E_eV)
            % MATERIAL_INDEX Complex index of a registered material at E_eV,
            % in RETICOLO's convention: 1 - delta + 1i*beta.
            %
            %   n = Blazr.material_index(material, E_eV)
            %
            % See also Blazr.set_material
            tab = Blazr.material_registry('get', material);
            n = conj(interp1(tab.E_eV, tab.n_c, E_eV));
        end

        function tab = material_registry(action, name, tab)
            % MATERIAL_REGISTRY Storage behind set_material/material_index.
            persistent registry
            if isempty(registry)
                registry = containers.Map();
            end
            switch action
                case 'set'
                    registry(name) = tab;
                case 'get'
                    if ~isKey(registry, name)
                        error('Blazr:unknownMaterial', ...
                            ['unknown material ''%s'': register its index with ' ...
                            'Blazr.set_material first (xreticolo does this for ' ...
                            'any valid formula, e.g. ''Au'' or ''SiO2@2.2'')'], name);
                    end
                    tab = registry(name);
            end
        end

        % beam size
        function [alphas_rad, betas_rad, thetas_rad] = vls_trajectory(Es_eV, E0_eV, g_lpm, p_m, q_m, c)
        % VLS_TRAJECTORY
        %   [alpha_rad, betas_rad, thetas_rad] = Gen4.vls_trajectory(lambdas_m, lambda0_m, k0, p_m, q_m, c)
        %   for 1st order
        %
        % See also ...
        
        % for the design wavelength
        
        lambdas_m = Blazr.h*Blazr.c/Blazr.eV/Es_eV;
        lambda0_m = Blazr.h*Blazr.c/Blazr.eV/E0_eV;

        % diffraction order [hardcoded]
        m = 1;
        
            x0= (-(2*m*lambda0_m*g_lpm)+sqrt((2*m*lambda0_m*g_lpm)^2-4*(c^2-1)*(1-m^2*lambda0_m^2*g_lpm^2-c^2)))/(2*(c^2-1));
            y0 = -sqrt(1-c^2*(1-x0^2));
            alpha0_rad = asin(x0);
            beta0_rad = asin(y0);
            
            % defocus coefficient
            b2 = (cos(alpha0_rad).^2/p_m + cos(beta0_rad).^2/q_m)/(2*g_lpm*lambda0_m);
                       
            alphas_rad = zeros(1,length(lambdas_m));
            betas_rad  = zeros(1,length(lambdas_m));
            thetas_rad = zeros(1,length(lambdas_m));
            for i_e=1:length(lambdas_m)
                lambda_m  = lambdas_m(i_e);
                
                p2 = -(1/p_m+1/q_m);
                p1 = 2*m*g_lpm*lambda_m/q_m;
                p0 = (1/p_m + 1/q_m - m^2*g_lpm^2*lambda_m^2/q_m - 2*m*g_lpm*b2*lambda_m);
                
                x = (-p1-sqrt(p1^2-4*p2*p0))/(2*p2);
                alpha_rad = asin(x);
                
                y = x-m*g_lpm*lambda_m;
                beta_rad = -asin(y);
                
                theta_rad = (alpha_rad - beta_rad)/2;
                
                alphas_rad(i_e) = alpha_rad;
                betas_rad(i_e)  = beta_rad;
                thetas_rad(i_e) = theta_rad;
            end
        end

        
        function [alphas_rad, betas_rad] = trajectory_vls(lambdas_m, lambda0_m, k0, p_m, q_m, c)
            % TRAJECTORY_VLS Calculate the monochromator trajectory for a VLS
            %   Blazr.trajectory_vls(lambdas_m, lambda0_m, k0, p_m, q_m, c)
            %
            % See also BLAZR.TRAJECTORY_C
            
            % diffracted order
            m = 1;
            
            % Energies
            Es_eV = Blazr.h*Blazr.c/Blazr.eV./lambdas_m;
            
            beta0 = @(alpha_rad) asin(m*lambda0_m*k0-sin(alpha_rad));
            fun0 = @(alpha_rad) sin(alpha_rad) + sin(-acos(c*cos(alpha_rad))) - m*lambda0_m*k0;
            
            % angles at optimized wavelength
            alpha0_rad = fzero(fun0, pi/2);
            beta0_rad = beta0(alpha0_rad);
            
            % linear coefficient
            b2 = 1/(2*m*lambda0_m*k0)*(cos(alpha0_rad).^2/p_m+cos(beta0_rad).^2/q_m);
            
            alphas_rad = zeros(1, length(Es_eV));
            betas_rad  = zeros(1, length(Es_eV));
            cs         = zeros(1, length(Es_eV));
            for i_l = 1:length(Es_eV)
                lambda_m = lambdas_m(i_l);
                beta = @(alpha_rad) asin(m*lambda_m*k0-sin(alpha_rad));
                fun2 = @(alpha_rad) cos(alpha_rad).^2/p_m+cos(beta(alpha_rad)).^2/q_m - m*2*b2*lambda_m*k0;
                alphas_rad(i_l) = fzero(fun2, pi/2);
                betas_rad( i_l)  = beta(alphas_rad(i_l));
                cs(i_l) = cos(betas_rad(i_l))/cos(alphas_rad(i_l));
            end
            
        end
        
        
        function [b2, b3, b4] = VLS_parameters(lambda_m, k0, alpha_rad, beta_rad, p_m, q_m)
            % VLS_PARAMETERS Gives the VLS parameters for a specific setting
            %   [b2, b3, b4] = VLS_parameters(lambda_m, k0, alpha_rad, beta_rad, p_m, q_m)
            %
            %   based on doi.org/10.1016/j.nima.2004.09.007
            %
            % See also ...
            
            warning('be careful, not fully tested!')
            
            % linear coefficient
            b2 = 1/(2*m*lambda_m*k0)*(cos(alpha_rad).^2/p_m+cos(beta_rad).^2/q_m);
            b3 = 1/(2*m*lambda_m*k0)*(cos(alpha_rad).^2.*sin(alpha_rad)/p_m...
                -cos(beta_rad).^2.*sin(beta_rad)/q_m);
            b4 = 1/(8*m*lambda_m*k0)*( cos(alpha_rad).^2.*(4*sin(alpha_rad).^2-cos(alpha_rad).^2)/p_m ...
                +cos(beta_rad).^2.*(4*sin(beta_rad).^2-cos(beta_rad).^2)/q_m);
            
        end
        
        
        function eta = efficiency_lamellar(pitch_m, ...
                thickness_m, wavelength_m, grazing_angle_rad, material)
            % EFFICIENCY_LAMELLAR Diffraction efficiency of a lamellar grating.
            %
            %   eta = Blazr.efficiency_lamellar(pitch_m, ...
            %            thickness_m, wavelength_m, grazing_angle_rad, material)
            %
            % See also Blazr.efficiency_blazed
            
            % requires reticolo and list of material indices
            
            
            % fixed parameters
            
            % polarisation
            pol  = 1; % 1:TE   -1:TM
            % number of Fourier orders
            nn = 10;
            
            
            addpath(genpath('RETICOLO V7'))
            retio
            
            % grating pitch
            p_nm  = pitch_m*1e9;
            
            % angle of incidence
            theta0_deg=(pi/2-grazing_angle_rad)*180/pi;
            % thickness
            th_nm = thickness_m*1e9;
            
            beta0 = sin(theta0_deg*pi/180);
            
            parm = res0(pol);  % parameter init
            
            % wavelength
            lambda_nm = wavelength_m*1e9;
            
            % complex index of gold
            %n_au = 1-2.1062E-03+1i*1.0306E-03;
            n_au = Blazr.material_index(material, Blazr.h*Blazr.c/Blazr.eV/(lambda_nm*1e-9));
            
            % description of textures
            textures{1} = 1; % top medium
            textures{2} = n_au; % bottom medium
            textures{3} ={[-p_nm/2,0],[1, n_au]};
            
            % initialisation
            parm.res1.trace= 0;
            aa = res1(lambda_nm, p_nm, textures, nn, beta0, parm);
            
            profile = {[0,th_nm,0] ,[1,3,2]};
            
            ef = res2(aa, profile);
            % grating efficiency
            eta = ef.inc_top_reflected.efficiency{-1};
            
            retio
            
        end

                function eta = efficiency_lamellar_duty(pitch_m, ...
                thickness_m, wavelength_m, grazing_angle_rad, material, duty)
            % EFFICIENCY_LAMELLAR Diffraction efficiency of a lamellar grating.
            %
            %   eta = Blazr.efficiency_lamellar_duty(pitch_m, ...
            %            thickness_m, wavelength_m, grazing_angle_rad, material, duty)
            %
            % See also Blazr.efficiency_blazed
            
            % requires reticolo and list of material indices
            
            
            % fixed parameters
            
            % polarisation
            pol  = 1; % 1:TE   -1:TM
            % number of Fourier orders
            nn = 10;
            
            
            addpath(genpath('RETICOLO V7'))
            retio
            
            % grating pitch
            p_nm  = pitch_m*1e9;
            
            % angle of incidence
            theta0_deg=(pi/2-grazing_angle_rad)*180/pi;
            % thickness
            th_nm = thickness_m*1e9;
            
            beta0 = sin(theta0_deg*pi/180);
            
            parm = res0(pol);  % parameter init
            
            % wavelength
            lambda_nm = wavelength_m*1e9;
            
            % complex index of gold
            %n_au = 1-2.1062E-03+1i*1.0306E-03;
            n_au = Blazr.material_index(material, Blazr.h*Blazr.c/Blazr.eV/(lambda_nm*1e-9));
            
            % description of textures
            textures{1} = 1; % top medium
            textures{2} = n_au; % bottom medium
            textures{3} ={[-p_nm*duty,0],[1, n_au]};
            
            % initialisation
            parm.res1.trace= 0;
            aa = res1(lambda_nm, p_nm, textures, nn, beta0, parm);
            
            profile = {[0,th_nm,0] ,[1,3,2]};
            
            
%                         % show if needed
%             x=linspace(-p_nm,p_nm,501);% on trace 2 periodes
%             parm.res3.trace=1 ; % trace automatique
%             parm.res3.cale=[];
%             parm.res3.npts=[10,80,10];
%             [e,z,o]=res3(x,aa,profile,1,parm);
%             axis square
%             set(gcf,'WindowStyle','docked')
            
            ef = res2(aa, profile);
            % grating efficiency
            eta = ef.inc_top_reflected.efficiency{-1};
            
            retio
            
        end
        
        function eta = efficiency_lamellar_higher(pitch_m, ...
                thickness_m, wavelength_m, grazing_angle_rad, material, duty, order)
            % EFFICIENCY_LAMELLAR_HIGHER Diffraction efficiency of a lamellar grating.
            %
            %   eta = Blazr.efficiency_lamellar_higher(pitch_m, ...
            %            thickness_m, wavelength_m, grazing_angle_rad, material, duty, order)
            %
            % See also Blazr.efficiency_blazed
            
            % requires reticolo and list of material indices
            
            
            % fixed parameters
            
            % polarisation
            pol  = 1; % 1:TE   -1:TM
            % number of Fourier orders
            nn = 10;
            
            
            addpath(genpath('RETICOLO V7'))
            retio
            
            % grating pitch
            p_nm  = pitch_m*1e9;
            
            % angle of incidence
            theta0_deg=(pi/2-grazing_angle_rad)*180/pi;
            % thickness
            th_nm = thickness_m*1e9;
            
            beta0 = sin(theta0_deg*pi/180);
            
            parm = res0(pol);  % parameter init
            
            % wavelength
            lambda_nm = wavelength_m*1e9;
            
            % complex index of gold
            %n_au = 1-2.1062E-03+1i*1.0306E-03;
            n_au = Blazr.material_index(material, Blazr.h*Blazr.c/Blazr.eV/(lambda_nm*1e-9));
            
            % description of textures
            textures{1} = 1; % top medium
            textures{2} = n_au; % bottom medium
            textures{3} ={[-p_nm*duty,0],[1, n_au]};
            
            % initialisation
            parm.res1.trace= 0;
            aa = res1(lambda_nm, p_nm, textures, nn, beta0, parm);
            
            profile = {[0,th_nm,0] ,[1,3,2]};
            
            ef = res2(aa, profile);
            % grating efficiency
            eta = ef.inc_top_reflected.efficiency{-order};
            
            retio
            
        end

        function eta = efficiency_lamellarx(g_lpm, ...
                thickness_m, E_eV, grazing_angle_rad, material, duty, order)
            % EFFICIENCY_LAMELLAR_HIGHER Diffraction efficiency of a lamellar grating.
            %
            %   eta = Blazr.efficiency_lamellar_higher(pitch_m, ...
            %            thickness_m, wavelength_m, grazing_angle_rad, material, duty, order)
            %
            % See also Blazr.efficiency_blazed

            % requires reticolo and list of material indices


            % fixed parameters

            % polarisation
            pol  = 1; % 1:TE   -1:TM
            % number of Fourier orders
            nn = 10;

            pitch_m = 1/g_lpm;
            wavelength_m = Blazr.h*Blazr.c/Blazr.eV./E_eV;


            addpath(genpath('RETICOLO V7'))
            retio

            % grating pitch
            p_nm  = pitch_m*1e9;

            % angle of incidence
            theta0_deg=(pi/2-grazing_angle_rad)*180/pi;
            % thickness
            th_nm = thickness_m*1e9;

            beta0 = sin(theta0_deg*pi/180);

            parm = res0(pol);  % parameter init

            % wavelength
            lambda_nm = wavelength_m*1e9;

            % complex index of gold
            %n_au = 1-2.1062E-03+1i*1.0306E-03;
            n_au = Blazr.material_index(material, Blazr.h*Blazr.c/Blazr.eV/(lambda_nm*1e-9));

            % description of textures
            textures{1} = 1; % top medium
            textures{2} = n_au; % bottom medium
            textures{3} ={[-p_nm*duty,0],[1, n_au]};

            % initialisation
            parm.res1.trace= 0;
            aa = res1(lambda_nm, p_nm, textures, nn, beta0, parm);

            profile = {[0,th_nm,0] ,[1,3,2]};

            ef = res2(aa, profile);
            % grating efficiency
            eta = ef.inc_top_reflected.efficiency{-order};

            retio

        end

        
        function eta = efficiency_blazed(pitch_m, ...
                thickness_m, wavelength_m, grazing_angle_rad, material)
            % EFFICIENCY_BLAZED Diffraction efficiency of a blazed grating.
            %
            %   eta = Blazr.efficiency_blazed(pitch_m, ...
            %            thickness_m, wavelength_m, grazing_angle_rad, material)
            %
            % See also Blazr.efficiency_blazed
            
            % clear;
            addpath(genpath('RETICOLO V7'))
            retio
            
            
            % number of Fourier orders
            nn = 10;
            
            % number of blazed layers
            N_blaze_layers = 20;
            
            % grating pitch
            p_nm  = pitch_m*1e9;
            
            % angle of incidence
            theta0_deg = (pi/2-grazing_angle_rad)*180/pi;
            % thickness
            th_nm = thickness_m*1e9;
            
            %beta0 = th_nm*sin(theta0_deg*pi/180);
            beta0 = sin(theta0_deg*pi/180);
            
            % polarisation
            pol = -1; % 1:TE   -1:TM
            parm = res0(pol);  % parameter init
            
            % wavelength
            lambda_nm = wavelength_m*1e9;
            
            % complex index of gold
            n_mat = Blazr.material_index(material, Blazr.h*Blazr.c/Blazr.eV/(lambda_nm*1e-9));
            %n_mat = 1-2.1062E-03+1i*1.0306E-03;
            
            textures = cell(1,N_blaze_layers+2);
            
            textures{1} = 1; % top medium
            textures{N_blaze_layers+2} = n_mat; % bottom medium
            
            A1 = zeros(1,N_blaze_layers);
            A2 = zeros(1,N_blaze_layers);
            for i_l = 1:N_blaze_layers
                textures{i_l+1} ={[-(i_l-1)*p_nm/N_blaze_layers,0],[1, n_mat]};
                A1(i_l) = th_nm/(N_blaze_layers);
                A2(i_l) = i_l+1;
            end
            
            profile = {[0,A1,0] ,[1,A2,(N_blaze_layers+2)]};
            
            % initialisation
            parm.res1.trace= 0;
            aa = res1(lambda_nm, p_nm, textures, nn, beta0, parm);
            
            % show if needed
            %x=linspace(-p_nm,p_nm,501);% on trace 2 periodes
            %parm.res3.trace=1 ; % trace automatique
            %parm.res3.cale=[];
            %parm.res3.npts=[10,80,10];
            %[e,z,o]=res3(x,aa,profile,1,parm);
            %axis square
            %set(gcf,'WindowStyle','docked')
            
            ef = res2(aa, profile, parm);
            % grating efficiency
            eta = ef.inc_top_reflected.efficiency{-1};
        end
        
        function eta = efficiency_blazedx(g_lpm, ...
                blazed_angle_deg, E_eV, grazing_angle_rad, material, order)
            % EFFICIENCY_BLAZEDX Diffraction efficiency of a blazed grating.
            %
            % eta = efficiency_blazedx(g_lpm, ...
            %                 blazed_angle_deg, wavelength_m, grazing_angle_rad, material, order)
            
            % clear;
            addpath(genpath('RETICOLO V7'))
            retio
            
            pitch_m = 1/g_lpm;
            wavelength_m = Blazr.h*Blazr.c/Blazr.eV./E_eV;
            
            % number of Fourier orders
            nn = 10;
            
            % number of blazed layers
            N_blaze_layers = 20;
            
            % grating pitch
            p_nm  = pitch_m*1e9;
            
            % angle of incidence
            theta0_deg = (pi/2-grazing_angle_rad)*180/pi;
            % thickness


            thickness_m = 1/g_lpm*tan(blazed_angle_deg*pi/180);
            th_nm = thickness_m*1e9;
            
            %beta0 = th_nm*sin(theta0_deg*pi/180);
            beta0 = sin(theta0_deg*pi/180);
            
            % polarisation
            pol = -1; % 1:TE   -1:TM
            parm = res0(pol);  % parameter init
            
            % wavelength
            lambda_nm = wavelength_m*1e9;
            
            % complex index of gold
            n_mat = Blazr.material_index(material, Blazr.h*Blazr.c/Blazr.eV/(lambda_nm*1e-9));
            %n_mat = 1-2.1062E-03+1i*1.0306E-03;
            
            textures = cell(1,N_blaze_layers+2);
            
            textures{1} = 1; % top medium
            textures{N_blaze_layers+2} = n_mat; % bottom medium
            
            A1 = zeros(1,N_blaze_layers);
            A2 = zeros(1,N_blaze_layers);
            for i_l = 1:N_blaze_layers
                textures{i_l+1} ={[-(i_l-1)*p_nm/N_blaze_layers,0],[1, n_mat]};
                A1(i_l) = th_nm/(N_blaze_layers);
                A2(i_l) = i_l+1;
            end
            
            profile = {[0,A1,0] ,[1,A2,(N_blaze_layers+2)]};
            
            % initialisation
            parm.res1.trace= 0;
            aa = res1(lambda_nm, p_nm, textures, nn, beta0, parm);
            
            % show if needed
            %x=linspace(-p_nm,p_nm,501);% on trace 2 periodes
            %parm.res3.trace=1 ; % trace automatique
            %parm.res3.cale=[];
            %parm.res3.npts=[10,80,10];
            %[e,z,o]=res3(x,aa,profile,1,parm);
            %axis square
            %set(gcf,'WindowStyle','docked')
            
            ef = res2(aa, profile, parm);
            % grating efficiency
            eta = ef.inc_top_reflected.efficiency{-order};
        end

        function eta = efficiency_profile(x_m, y_m, g_lpm, E_eV, ...
                grazing_angle_rad, material, order, n_layers, nn, pol)
            % EFFICIENCY_PROFILE Diffraction efficiency of a grating with an
            % arbitrary groove profile, e.g. measured by AFM.
            %
            %   eta = Blazr.efficiency_profile(x_m, y_m, g_lpm, E_eV, ...
            %            grazing_angle_rad, material, order, n_layers, nn, pol)
            %
            % x_m, y_m  one period of the groove profile [m]: positions
            %           (non-decreasing; a repeated x makes a vertical wall)
            %           and heights. The period is 1/g_lpm; the profile is
            %           closed back to its first point at x_m(1) + 1/g_lpm.
            % order     diffraction order(s), with the sign convention of
            %           efficiency_blazedx: a profile that rises with x is
            %           blazed for +1. A vector gives one efficiency each.
            % n_layers  number of slices (default 100)
            % nn        number of Fourier orders, -nn..nn (default 20)
            % pol       1 for TE, -1 for TM (default -1, as efficiency_blazedx)
            %
            % The profile is cut into n_layers slices of equal thickness. In
            % each, material fills wherever the profile is above the slice's
            % mid-height, with linearly interpolated edges and any number of
            % material intervals per slice. A staircase profile therefore
            % reproduces efficiency_blazedx, and a rectangular one
            % efficiency_lamellarx, exactly.
            %
            % See also Blazr.profile_layers, Blazr.efficiency_blazedx
            if nargin < 8 || isempty(n_layers), n_layers = 100; end
            if nargin < 9 || isempty(nn), nn = 20; end
            if nargin < 10 || isempty(pol), pol = -1; end

            pitch_m = 1/g_lpm;
            [layers, height_m] = Blazr.profile_layers(x_m, y_m, pitch_m, n_layers);

            addpath(genpath('RETICOLO V7'))
            retio

            p_nm = pitch_m*1e9;
            lambda_nm = Blazr.h*Blazr.c/Blazr.eV/E_eV*1e9;
            n_mat = Blazr.material_index(material, Blazr.h*Blazr.c/Blazr.eV/(lambda_nm*1e-9));

            % textures: air on top, the slices from top to bottom, substrate
            textures = cell(1, n_layers+2);
            textures{1} = 1;
            textures{n_layers+2} = n_mat;
            for j = 1:n_layers
                layer = layers{n_layers-j+1};  % layers{} is bottom first
                indices = 1 + layer.filled*(n_mat-1);
                if numel(layer.edges_m) == 1
                    textures{j+1} = indices;  % homogeneous slice
                else
                    % RETICOLO: discontinuities, then the index left of each
                    textures{j+1} = {layer.edges_m*1e9, indices};
                end
            end
            th_nm = height_m*1e9/n_layers;
            profile = {[0, th_nm*ones(1,n_layers), 0], [1, 2:(n_layers+1), n_layers+2]};

            parm = res0(pol);
            parm.res1.trace = 0;
            beta0 = sin(pi/2-grazing_angle_rad);
            aa = res1(lambda_nm, p_nm, textures, nn, beta0, parm);
            ef = res2(aa, profile, parm);

            eta = zeros(size(order));
            for i_o = 1:numel(order)
                e = ef.inc_top_reflected.efficiency{-order(i_o)};
                if isempty(e)
                    e = 0;  % order does not propagate
                end
                eta(i_o) = e;
            end

            retio
        end

        function eta = efficiency_slices(pitch_m, wavelength_m, ...
                grazing_angle_rad, n_re, n_im, n_edges, edges_m, codes, ...
                slice_textures, heights_m, order, nn, pol)
            % EFFICIENCY_SLICES efficiency of a grating given as slices
            %   eta = Blazr.efficiency_slices(pitch_m, wavelength_m, ...
            %           grazing_angle_rad, n_re, n_im, n_edges, edges_m, ...
            %           codes, slice_textures, heights_m, order, nn, pol)
            %
            % The low-level solver behind xreticolo's coated profiles: the
            % caller has already cut the grating (substrate, coatings) into
            % slices, listed from the top down, each made of one of a set
            % of distinct textures (RETICOLO solves each texture once).
            %
            % n_re, n_im   refractive indices, RETICOLO convention
            %              (n = 1 - delta + i*beta); n(1) is the top medium
            %              and n(end) the substrate (bottom medium)
            % n_edges(k)   number of segments in texture k (0: homogeneous)
            % edges_m      segment starts within one period [0, pitch_m),
            %              the first at 0, all textures concatenated [m]
            % codes        index into n of each segment's material, all
            %              textures concatenated (one code for a
            %              homogeneous texture)
            % slice_textures  texture (1-based) of each slice
            % heights_m    thickness of each slice [m]
            % order        diffraction order(s), sign as efficiency_blazedx
            % nn, pol      Fourier orders (-nn..nn); 1 for TE, -1 for TM
            addpath(genpath('RETICOLO V7'))
            retio

            n = n_re(:).' + 1i*n_im(:).';
            p_nm = pitch_m*1e9;
            lambda_nm = wavelength_m*1e9;
            n_textures = numel(n_edges);

            textures = cell(1, n_textures+2);
            textures{1} = n(1);
            textures{n_textures+2} = n(end);
            i_edge = 0;
            i_code = 0;
            for j = 1:n_textures
                k = n_edges(j);
                if k == 0
                    textures{j+1} = n(codes(i_code+1));
                    i_code = i_code + 1;
                else
                    x_nm = [edges_m(i_edge+(1:k)), pitch_m]*1e9;
                    c = codes(i_code+(1:k));
                    % RETICOLO: each point carries the index left of it, so
                    % the segment ends; the first segment wraps round
                    textures{j+1} = {x_nm(2:end), n(c)};
                    i_edge = i_edge + k;
                    i_code = i_code + k;
                end
            end
            profile = {[0, heights_m(:).'*1e9, 0], ...
                [1, slice_textures(:).'+1, n_textures+2]};

            parm = res0(pol);
            parm.res1.trace = 0;
            beta0 = sin(pi/2-grazing_angle_rad);
            aa = res1(lambda_nm, p_nm, textures, nn, beta0, parm);
            ef = res2(aa, profile, parm);

            eta = zeros(size(order));
            for i_o = 1:numel(order)
                e = ef.inc_top_reflected.efficiency{-order(i_o)};
                if isempty(e)
                    e = 0;  % order does not propagate
                end
                eta(i_o) = e;
            end

            retio
        end

        function [layers, height_m] = profile_layers(x_m, y_m, pitch_m, n_layers)
            % PROFILE_LAYERS Slice one period of a groove profile into layers.
            %
            %   [layers, height_m] = Blazr.profile_layers(x_m, y_m, pitch_m, n_layers)
            %
            % layers{k}, k = 1 (bottom) .. n_layers (top), has fields
            %   edges_m  right ends of the slice's segments, in (0, pitch_m],
            %            the last one being pitch_m
            %   filled   true where the segment ending at edges_m is material
            % height_m   peak-to-valley height; each slice is height_m/n_layers
            %
            % See also Blazr.efficiency_profile
            x = x_m(:).';
            y = y_m(:).';
            if numel(x) ~= numel(y) || numel(x) < 2
                error('Blazr:profile', ...
                    'x_m and y_m must be vectors of the same length, with at least 2 points');
            end
            if any(~isfinite(x)) || any(~isfinite(y))
                error('Blazr:profile', 'x_m and y_m must not contain NaN or Inf');
            end
            if any(diff(x) < 0)
                error('Blazr:profile', 'x_m must be non-decreasing (one period, left to right)');
            end
            if n_layers < 1 || n_layers ~= round(n_layers)
                error('Blazr:profile', 'n_layers must be a positive integer');
            end

            tol = 1e-9*pitch_m;
            x = x - x(1);
            if x(end) > pitch_m + tol
                error('Blazr:profile', ...
                    ['the profile spans %.6g m, more than one period (1/g_lpm = %.6g m): ' ...
                    'give a single period'], x(end), pitch_m);
            end
            x(end) = min(x(end), pitch_m);
            % close the period: back to the first point (a vertical wall if
            % the profile already reaches the end of the period)
            x(end+1) = pitch_m;
            y(end+1) = y(1);

            y = y - min(y);
            height_m = max(y);

            layers = cell(1, n_layers);
            for k = 1:n_layers
                s = y - (k-0.5)*height_m/n_layers;
                above = s > 0;
                i_c = find(above(1:end-1) ~= above(2:end));
                % linearly interpolated crossings (a vertical wall gives its x)
                x_c = x(i_c) + (x(i_c+1)-x(i_c)).*s(i_c)./(s(i_c)-s(i_c+1));
                edges = [x_c, pitch_m];
                filled = mod(above(1) + (0:numel(x_c)), 2) == 1;

                % drop zero-width segments, then merge equal neighbours
                starts = [0, edges(1:end-1)];
                keep = (edges - starts) > tol;
                edges = edges(keep);
                filled = filled(keep);
                same = [filled(1:end-1) == filled(2:end), false];
                edges(same) = [];
                filled(same) = [];
                edges(end) = pitch_m;

                layers{k} = struct('edges_m', edges, 'filled', filled);
            end
        end

        function eta = efficiency_blazed_higher_flipped(pitch_m, ...
                thickness_m, wavelength_m, grazing_angle_rad, material, order)
            % EFFICIENCY_BLAZED Diffraction efficiency of a blazed grating.
            %
            %   eta = Blazr.efficiency_blazed_higher(pitch_m, ...
            %            thickness_m, wavelength_m, grazing_angle_rad, material, order)
            %
            % See also Blazr.efficiency_blazed
            
            % clear;
            addpath(genpath('RETICOLO V7'))
            retio
            
            
            % number of Fourier orders
            nn = 10;
            
            % number of blazed layers
            N_blaze_layers = 20;
            
            % grating pitch
            p_nm  = pitch_m*1e9;
            
            % angle of incidence
            theta0_deg = (pi/2-grazing_angle_rad)*180/pi;
            % thickness
            th_nm = thickness_m*1e9;
            
            %beta0 = th_nm*sin(theta0_deg*pi/180);
            beta0 = sin(theta0_deg*pi/180);
            
            % polarisation
            pol = -1; % 1:TE   -1:TM
            parm = res0(pol);  % parameter init
            
            % wavelength
            lambda_nm = wavelength_m*1e9;
            
            % complex index of gold
            n_mat = Blazr.material_index(material, Blazr.h*Blazr.c/Blazr.eV/(lambda_nm*1e-9));
            %n_mat = 1-2.1062E-03+1i*1.0306E-03;
            
            textures = cell(1,N_blaze_layers+2);
            
            textures{1} = 1; % top medium
            textures{N_blaze_layers+2} = n_mat; % bottom medium
            
            A1 = zeros(1,N_blaze_layers);
            A2 = zeros(1,N_blaze_layers);
            for i_l = 1:N_blaze_layers
                textures{i_l+1} ={[-(i_l-1)*p_nm/N_blaze_layers,0],[1, n_mat]};
                A1(i_l) = th_nm/(N_blaze_layers);
                A2(i_l) = i_l+1;
            end
            
            profile = {[0,A1,0] ,[1,A2,(N_blaze_layers+2)]};
            
            % initialisation
            parm.res1.trace= 0;
            aa = res1(lambda_nm, p_nm, textures, nn, beta0, parm);
            
            % show if needed
            %x=linspace(-p_nm,p_nm,501);% on trace 2 periodes
            %parm.res3.trace=1 ; % trace automatique
            %parm.res3.cale=[];
            %parm.res3.npts=[10,80,10];
            %[e,z,o]=res3(x,aa,profile,1,parm);
            %axis square
            %set(gcf,'WindowStyle','docked')
            
            ef = res2(aa, profile, parm);
            % grating efficiency
            eta = ef.inc_top_reflected.efficiency{-order};
        end
        
        
        function eta = efficiency_blazed_anti(pitch_m, ...
                thickness_m, wavelength_m, grazing_angle_rad, material, ...
                frac_anti)
            retio
            % number of Fourier orders
            nn = 20;

            % number of blazed layers
            N_blaze_layers = 100;

            % grating pitch
            p_nm  = pitch_m*1e9;

            % angle of incidence
            theta0_deg = (pi/2-grazing_angle_rad)*180/pi;
            % thickness
            th_nm = thickness_m*1e9;

            %beta0 = th_nm*sin(theta0_deg*pi/180);
            beta0 = sin(theta0_deg*pi/180);

            % polarisation
            pol = -1; % 1:TE   -1:TM
            parm = res0(pol);  % parameter init

            % wavelength
            lambda_nm = wavelength_m*1e9;

            % complex index of gold
            n_mat = Blazr.material_index(material, Blazr.h*Blazr.c/Blazr.eV/(lambda_nm*1e-9));

            textures = cell(1,N_blaze_layers+2);

            textures{1} = 1; % top medium
            textures{N_blaze_layers+2} = n_mat; % bottom medium

            A1 = zeros(1,N_blaze_layers);
            A2 = zeros(1,N_blaze_layers);

            for i_l = 1:N_blaze_layers
                textures{i_l+1} ={[-(i_l-1)*p_nm*(1-frac_anti)/N_blaze_layers,+(i_l-1)*p_nm*(frac_anti)/N_blaze_layers,0],[1, n_mat, 1]};
                A1(i_l) = th_nm/(N_blaze_layers);
                A2(i_l) = i_l+1;
            end

            profile = {[0,A1,0] ,[1,A2,(N_blaze_layers+2)]};

            % initialisation
            parm.res1.trace= 0;
            aa = res1(lambda_nm, p_nm, textures, nn, beta0, parm);

            % show if needed
%             x=linspace(-p_nm,p_nm,501);% on trace 2 periodes
%             parm.res3.trace=1 ; % trace automatique
%             parm.res3.cale=[];
%             parm.res3.npts=[10,80,10];
%             [e,z,o]=res3(x,aa,profile,1,parm);
%             axis square
%             set(gcf,'WindowStyle','docked')

            ef = res2(aa, profile, parm);
            % grating efficiency
            eta = ef.inc_top_reflected.efficiency{-1};
        end
        
        
        
        
        
        
        
        
        
    end
end