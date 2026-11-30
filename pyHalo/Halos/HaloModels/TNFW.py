from pyHalo.Halos.halo_base import Halo
import numpy as np
from pyHalo.Halos.tnfw_halo_util import tnfw_mass_fraction, cubic_real_roots
from lenstronomy.LensModel.Profiles.tnfw import TNFW

_TNFW_PROF = TNFW()

class TNFWFieldHalo(Halo):
    # we use the pseudo nfw methods to normalize profile
    _pseudo_nfw = False
    """
    The base class for a truncated NFW halo
    """
    def __init__(self, mass, x, y, r3d, z,
                 sub_flag, lens_cosmo_instance, args,
                 truncation_class, concentration_class, unique_tag):
        """
        See documentation in base class (Halos/halo_base.py)
        """
        self._lens_cosmo = lens_cosmo_instance
        self._concentration_class = concentration_class
        self._truncation_class = truncation_class
        self.tnfw_lenstronomy = _TNFW_PROF
        mdef = 'TNFW'
        super(TNFWFieldHalo, self).__init__(mass, x, y, r3d, mdef, z, sub_flag,
                                           lens_cosmo_instance, args, unique_tag)

    @classmethod
    def simple_setup(cls, mass, x, y, z, tau, lens_cosmo,
                     concentration_model='DIEMERJOYCE19'):
        """
        Creates an instance of the TNFWFieldHalo class with some default assumptions for the concentration-mass relation
        and truncation
        :param mass: halo mass
        :param x: halo x-coordinate [arcsec]
        :param y: halo y-coordinate [arcsec]
        :param z: halo redshift
        :param tau: the truncation radius in units of rs
        :param lens_cosmo: an instance of lens_cosmo class
        :param concentration_model: the concentration-mass relation model
        :return: an instance of TNFWFieldHalo class
        """
        r3d = None
        sub_flag = False
        args = {}
        if isinstance(concentration_model, str):
            from pyHalo.concentration_models import preset_concentration_models
            _c_model, _ = preset_concentration_models(concentration_model)
            concentration_class = _c_model(lens_cosmo.cosmo.astropy, scatter=False)
        else:
            concentration_class = concentration_model
        from pyHalo.truncation_models import truncation_models
        _t_model, _ = truncation_models('MULTIPLE_RS')
        truncation_class = _t_model(lens_cosmo, tau)
        return TNFWFieldHalo(mass, x, y, r3d, z, sub_flag, lens_cosmo, args,
                             truncation_class, concentration_class, 1.0)

    def deflection_angle(self, r_arcsec):
        """
        Compute the deflection angle as a function of radius in arcseconds
        :param r: radius in arcseconds
        :return: alpha(r)
        """

        lenstronomy_kwargs = self.lenstronomy_params[0][0]
        x = r_arcsec
        y = 0
        alpha_r, _ = self.tnfw_lenstronomy.derivatives(x,
                                          y,
                                          lenstronomy_kwargs['Rs'],
                                          lenstronomy_kwargs['alpha_Rs'],
                                          lenstronomy_kwargs['r_trunc'],
                                          center_x=0,
                                          center_y=0)
        return alpha_r

    def mass_2d(self, rmax, num_steps=1000):
        """
        Computes the projected mass enclosed inside a cylinder of radius rmax
        :param rmax: the cylinder radius [kpc], or 'r200'
        :param num_steps: not used; retained for backwards compatibility
        :return: the projected mass enclosed in units M_sun
        """
        if rmax == 'r200':
            rmax = self.nfw_params[-1]
        kwargs_lenstronomy = self.lenstronomy_params[0][0]
        kpc_per_arcsec = self._lens_cosmo.cosmo.kpc_proper_per_asec(self.z)
        sigma_crit_mpc = self._lens_cosmo.get_sigma_crit_lensing(self.z, self._lens_cosmo.z_source)
        sigma_crit_kpc = sigma_crit_mpc * 1e-6
        sigma_crit_arcsec = sigma_crit_kpc * kpc_per_arcsec ** 2
        rhos = self.tnfw_lenstronomy.alpha2rho0(kwargs_lenstronomy['alpha_Rs'], kwargs_lenstronomy['Rs'])
        m2d = self.tnfw_lenstronomy.mass_2d(rmax / kpc_per_arcsec,
                                            kwargs_lenstronomy['Rs'],
                                            rhos,
                                            kwargs_lenstronomy['r_trunc'])
        return sigma_crit_arcsec * m2d

    def deflection_angle(self, r_arcsec):
        """
        Compute the deflection angle as a function of radius in arcseconds
        :param r: radius in arcseconds
        :return: alpha(r)
        """

        lenstronomy_kwargs = self.lenstronomy_params[0][0]
        x = r_arcsec
        y = 0
        alpha_r, _ = self.tnfw_lenstronomy.derivatives(x,
                                            y,
                                            lenstronomy_kwargs['Rs'],
                                            lenstronomy_kwargs['alpha_Rs'],
                                            lenstronomy_kwargs['r_trunc'],
                                            center_x=0,
                                            center_y=0)
        return alpha_r

    def density_profile_3d(self, r, profile_args=None, scaling=1.0):
        """
        Computes the 3-D density profile of the halo
        :param r: distance from center of halo [kpc]
        :return: the density profile in units M_sun / kpc^3
        """
        if profile_args is None:
            c, rt = self.profile_args
        else:
            c, rt = profile_args
        rhos, rs, _ = self.nfw_params
        tau = rt / rs
        x = r / rs
        rho_nfw = rhos / x / (1 + x) ** 2
        return scaling * rho_nfw * tau ** 2 / (tau ** 2 + x ** 2)

    def mass_3d(self, rmax, profile_args=None):
        """
        Calculate the enclosed mass in 3D
        :param rmax:
        :param profile_args:
        :return:
        """
        if rmax == 'r200':
            rmax = self.nfw_params[1] * self.c
        rs = self.nfw_params[1]
        rho0 = self.nfw_params[0] * self._rescale_norm
        r_trunc = self.profile_args[1]
        return self.tnfw_lenstronomy.mass_3d(rmax, rs, rho0, r_trunc/rs)

    def density_profile_3d_lenstronomy(self, r, profile_args=None):
        """
        Computes the 3-D density profile of the halo
        :param r: distance from center of halo [kpc]
        :return: the density profile in units M_sun / kpc^3
        """
        prof = self.tnfw_lenstronomy
        kwargs_lenstronomy = self.lenstronomy_params[0][0]
        kpc_per_arcsec = self._lens_cosmo.cosmo.kpc_proper_per_asec(self.z)
        sigma_crit_mpc = self._lens_cosmo.get_sigma_crit_lensing(self.z, self._lens_cosmo.z_source)
        sigma_crit_kpc = sigma_crit_mpc * 1e-6
        factor = sigma_crit_kpc / kpc_per_arcsec
        rhos = prof.alpha2rho0(kwargs_lenstronomy['alpha_Rs'], kwargs_lenstronomy['Rs'])
        return factor*prof.density(r / kpc_per_arcsec, kwargs_lenstronomy['Rs'],
                                                    rhos,
                                                    kwargs_lenstronomy['r_trunc'])

    def density_profile_2d(self, r):
        """
        Computes the projected (2-D) mass density profile of the halo with lenstronomy
        :param r: projected distance from center of halo [kpc]
        :return: the projected mass density in units M_sun / kpc^2
        """
        prof = self.tnfw_lenstronomy
        kwargs_lenstronomy = self.lenstronomy_params[0][0]
        kpc_per_arcsec = self._lens_cosmo.cosmo.kpc_proper_per_asec(self.z)
        sigma_crit_mpc = self._lens_cosmo.get_sigma_crit_lensing(self.z, self._lens_cosmo.z_source)
        sigma_crit_kpc = sigma_crit_mpc * 1e-6
        rhos = prof.alpha2rho0(kwargs_lenstronomy['alpha_Rs'], kwargs_lenstronomy['Rs'])
        kappa = prof.density_2d(r / kpc_per_arcsec, 0.0,
                                kwargs_lenstronomy['Rs'],
                                rhos,
                                kwargs_lenstronomy['r_trunc'],
                                center_x=0,
                                center_y=0)
        return sigma_crit_kpc * kappa

    @property
    def lenstronomy_ID(self):
            """
            See documentation in base class (Halos/halo_base.py)
            """

            return ['TNFW']

    @property
    def c(self):
        """
        Computes the halo concentration (once)
        """
        if not hasattr(self, '_c'):
            self._c = self._concentration_class.nfw_concentration(self.mass, self.z_eval)
        return self._c

    @property
    def params_physical(self):
        """
        See documentation in base class (Halos/halo_base.py)
        """

        if not hasattr(self, '_params_physical'):
            [_, rt] = self.profile_args
            rhos, rs, r200 = self.nfw_params
            self._params_physical = {'rhos': rhos * self._rescale_norm, 'rs': rs, 'r200': r200, 'r_trunc_kpc': rt}

        return self._params_physical

    @property
    def lenstronomy_params(self):
        """
        See documentation in base class (Halos/halo_base.py)
        """
        if not hasattr(self, '_kwargs_lenstronomy'):

            [_, rt] = self.profile_args
            rhos_kpc, rs_kpc, _ = self.nfw_params
            rhos_mpc = rhos_kpc * 1e9
            rs_mpc = rs_kpc * 1e-3
            Rs_angle, theta_Rs = self._lens_cosmo.nfw_physical2angle_fromNFWparams(rhos_mpc,
                                                                                   rs_mpc,
                                                                                   self.z)
            x, y = round(float(self.x), 4), round(float(self.y), 4)
            Rs_angle = round(float(Rs_angle), 10)
            theta_Rs = round(float(theta_Rs), 10)
            r_trunc_arcsec = round(float(rt / self._lens_cosmo.cosmo.kpc_proper_per_asec(self.z)),10)
            kwargs = [{'alpha_Rs': self._rescale_norm * theta_Rs, 'Rs': Rs_angle,
                      'center_x': x, 'center_y': y, 'r_trunc': r_trunc_arcsec}]
            self._kwargs_lenstronomy = kwargs

        return self._kwargs_lenstronomy, None

    @property
    def profile_args(self):
        """
        See documentation in base class (Halos/halo_base.py)
        """
        if not hasattr(self, '_profile_args'):
            truncation_radius_kpc = self._truncation_class.truncation_radius_halo(self)
            self._profile_args = (self.c, truncation_radius_kpc)
        return self._profile_args

    @property
    def vmax_nfw(self):
        """
        Returns the maximum circular velocity in km/sec
        :return:
        """
        if not hasattr(self, '_vmax'):
            rhos, rs, _ = self.nfw_params
            _ = self.profile_args
            self._vmax = self._lens_cosmo.nfw_vmax(self._rescale_norm * rhos, rs)
        return self._vmax

    @property
    def pseudo_nfw(self):
        return False

    @staticmethod
    def log_derivative_inverse(gamma, rs, rt):
        """Find the radius where the log profile slope equals gamma."""
        tau = rt / rs
        A = -gamma - 5.0
        roots = cubic_real_roots(A, A + 2.0, (A + 2.0) * tau ** 2, (A + 4.0) * tau ** 2)
        x = [r for r in roots if r > 0]
        return float(x[0]) * rs

    @staticmethod
    def log_profile_slope(r, rs, rt):
        """
        Compute the logarithmic profile slope for an array of radial (in 3D) coordinates r
        :param r: distance from center of halo [kpc]
        :param profile_args: keyword arguments for the density profile; if not specified, uses the ones computed inside
        each halo class
        :return: the density profile in units M_sun / kpc^3
        """
        x, t = r/rs, rt/rs
        d_log_rho_d_log_r = -5 + 2/(1 + x) + (2 * t ** 2)/(t ** 2 + x ** 2)
        return d_log_rho_d_log_r

class TNFWSubhalo(TNFWFieldHalo):
    """
    Defines a truncated NFW halo that is a subhalo of the host dark matter halo
    """

    @classmethod
    def simple_setup(cls, mass, f_bound, z_infall, x, y, z, lens_cosmo,
                     concentration_model='DIEMERJOYCE19'):
        """
        Creates an instance of the TNFWSubhalo class with a specified bound mass, from which the density profile is
        computed using the tidal track
        :param mass:
        :param f_bound:
        :param z_infall:
        :param x:
        :param y:
        :param z:
        :param lens_cosmo:
        :return:
        """
        r3d = None
        sub_flag = True
        args = {}
        if isinstance(concentration_model, str):
            from pyHalo.concentration_models import preset_concentration_models
            _c_model, _ = preset_concentration_models(concentration_model)
            concentration_class = _c_model(lens_cosmo.cosmo.astropy, scatter=False)
        else:
            concentration_class = concentration_model
        from pyHalo.truncation_models import truncation_models
        _t_model, _ = truncation_models('TRUNCATION_GALACTICUS')
        truncation_class = _t_model(lens_cosmo, 5.0)
        tnfw_subhalo = TNFWSubhalo(mass, x, y, r3d, z, sub_flag, lens_cosmo, args,
                             truncation_class, concentration_class, 1.0)
        tnfw_subhalo._mbound_galacticus_definition = f_bound * mass
        tnfw_subhalo.set_infall_redshift(z_infall)
        return tnfw_subhalo

    @property
    def bound_mass(self):
        """
        Computes the mass inside the infall virial radius (with truncation effects included)
        :return: the mass inside r = c * r_s
        """
        if hasattr(self, '_kwargs_lenstronomy'):
            tau = self._kwargs_lenstronomy[0]['r_trunc'] / self._kwargs_lenstronomy[0]['Rs']
        else:
            params_physical = self.params_physical
            tau = params_physical['r_trunc_kpc'] / params_physical['rs']
        f = tnfw_mass_fraction(tau, self.c)
        return f * self.mass * self._rescale_norm

    @property
    def bound_mass_galacticus_definition(self):
        """
        Computes the mass inside the virial radius (with truncation effects included)
        :return: the mass inside r = c * r_s
        """
        if self._truncation_class.name in ['TruncationGalacticus',
                                            'TruncationGalacticusZinfall',
                                           'TruncationGalacticusKeeley24',
                                           'TruncationGalacticusApproxCDM']:
            pass
        else:
            raise Exception('this method can only be called when using one of the TruncationGalacticus class')
        if not hasattr(self, '_mbound_galacticus_definition'):
            self._mbound_galacticus_definition = self._truncation_class.calculate_mbound(self)
        return self._mbound_galacticus_definition

    @property
    def profile_args(self):
        """
        See documentation in base class (Halos/halo_base.py)
        """
        if not hasattr(self, '_profile_args'):
            # draw the bound mass once and cache it, so the profile and bound_mass_galacticus_definition agree
            if self._truncation_class.name in ['TruncationGalacticus',
                                               'TruncationGalacticusZinfall',
                                               'TruncationGalacticusApproxCDM']:
                mbound = self.bound_mass_galacticus_definition
                truncation_radius_kpc = self._truncation_class.truncation_radius_from_bound_mass(self, mbound)
            else:
                truncation_radius_kpc = self._truncation_class.truncation_radius_halo(self)
            self._profile_args = (self.c, truncation_radius_kpc)
        return self._profile_args

    @property
    def pseudo_nfw(self):
        return False
