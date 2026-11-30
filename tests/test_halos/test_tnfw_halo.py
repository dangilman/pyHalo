import numpy.testing as npt
from lenstronomy.Cosmo.lens_cosmo import LensCosmo as LensCosmoLenstronomy

from pyHalo.Halos.HaloModels.TNFW import TNFWSubhalo, TNFWFieldHalo
from pyHalo.Halos.concentration import ConcentrationDiemerJoyce
from pyHalo.Halos.tidal_truncation import TruncationRoche, TruncationGalacticusZinfall, TruncationGalacticusApproxCDM
from pyHalo.Halos.galacticus_truncation.transfer_function_density_profile import compute_r_te_and_f_t
from astropy.cosmology import FlatLambdaCDM
from pyHalo.Halos.lens_cosmo import LensCosmo
from pyHalo.Cosmology.cosmology import Cosmology
import pytest
import numpy as np
from pyHalo.PresetModels.cdm import CDM
from colossus.cosmology import cosmology
from colossus.halo import mass_so
from scipy.integrate import quad

class TestTNFWHalos(object):

    def setup_method(self):

        astropy = FlatLambdaCDM(70.0, 0.3)
        cosmo = Cosmology(astropy_instance=astropy)
        self.zhalo = 0.5
        self.zsource = 2.0
        self.lens_cosmo = LensCosmo(self.zhalo, self.zsource, cosmo)
        self.truncation_class = TruncationRoche(None, 100000000.0)
        self.concentration_class = ConcentrationDiemerJoyce(self.lens_cosmo, scatter=False)
        self.lclenstronomy = LensCosmoLenstronomy(self.zhalo, self.zsource, astropy)

    def test_rhos_rs_eval(self):
        """
        Test that rhos and rs are evaluated correctly for subhalos (meaning at infall)
        credit Charles Gannon
        """

        z_lens = 0.5
        z_source = 2
        cone_opening_angle_arcsec = 4
        sigma_sub = 1
        log_mlow, log_mhigh = 8, 13
        realization_pyhalo = CDM(
            z_lens,
            z_source,
            cone_opening_angle_arcsec=cone_opening_angle_arcsec,
            LOS_normalization=0,
            log_mlow=log_mlow,
            log_mhigh=log_mhigh,
            log_m_host=13,
            truncation_model_subhalos='TRUNCATION_GALACTICUS',
            log10_sigma_sub=sigma_sub,
            mass_threshold_sis=10**13
        )
        # Colossus
        cosmo = cosmology.setCosmology("planck18")
        rs_pyh = np.asarray([h.params_physical["rs"] for h in realization_pyhalo.halos])
        m_pyh = np.asarray([h.mass for h in realization_pyhalo.halos])
        z_pyh = np.asarray([h._z_infall for h in realization_pyhalo.halos])
        c_pyh = np.asarray([h.c for h in realization_pyhalo.halos])
        rv_pyh_col = [mass_so.M_to_R(m * cosmo.h, z, "200c") / cosmo.h for m, z in zip(m_pyh, z_pyh)]
        c_colossus = rv_pyh_col / rs_pyh
        npt.assert_almost_equal(c_pyh/c_colossus, np.ones_like(c_pyh),2)

    def test_simple_setup(self):
        mass = 10 ** 8
        x = 0.0
        y = 0.0
        z = 0.5
        tau = 2.2
        halo = TNFWFieldHalo.simple_setup(mass, x, y, z, tau, self.lens_cosmo)
        kwargs, _ = halo.lenstronomy_params
        npt.assert_almost_equal(kwargs[0]['r_trunc']/kwargs[0]['Rs'], tau, 3)

    def test_lenstronomy_params(self):

        m = 10 ** 8
        x = 0.5
        y = 1.0
        r3d = 100
        unique_tag = 1.0
        is_subhalo = False
        nfw_field_halo = TNFWFieldHalo(m, x, y, r3d, self.zhalo, is_subhalo, self.lens_cosmo, {},
                                      self.truncation_class, self.concentration_class, unique_tag)

        kwargs_halo, _ = nfw_field_halo.lenstronomy_params
        id = nfw_field_halo.lenstronomy_ID
        npt.assert_string_equal('TNFW', id[0])

        rho0, Rs, c, r200, M200 = self.lclenstronomy.nfw_angle2physical(kwargs_halo[0]['Rs'],
                                                                        kwargs_halo[0]['alpha_Rs'])
        npt.assert_almost_equal(M200/m, 1.0, 3)

        is_subhalo = True
        kwargs_profile = {'evaluate_mc_at_zlens': False}
        nfw_subhalo = TNFWSubhalo(m, x, y, r3d, self.zhalo, is_subhalo, self.lens_cosmo, kwargs_profile,
                                  self.truncation_class, self.concentration_class, unique_tag)
        c_subhalo = nfw_subhalo.c
        c_field = nfw_field_halo.c
        npt.assert_equal(True, c_subhalo <= c_field)

    def test_z_infall(self):
        m = 10 ** 8
        x = 0.5
        y = 1.0
        r3d = 100
        unique_tag = 1.0
        kwargs_profile = {'evaluate_mc_at_zlens': False, 'c_scatter': False, 'c_scatter_dex': 0.2}
        is_subhalo = True
        tnfw_subhalo = TNFWSubhalo(m, x, y, r3d, self.zhalo, is_subhalo, self.lens_cosmo, kwargs_profile,
                                  self.truncation_class, self.concentration_class, unique_tag)
        z_infall = tnfw_subhalo.z_infall
        npt.assert_equal(True, self.zhalo <= z_infall)

    def test_bound_mass(self):

        m = 10 ** 8
        x = 0.5
        y = 1.0
        r3d = 100
        unique_tag = 1.0
        kwargs_profile = {'evaluate_mc_at_zlens': False, 'c_scatter': False, 'c_scatter_dex': 0.2}
        is_subhalo = True
        truncation_class = TruncationRoche(None, 2.0)
        tnfw_subhalo = TNFWSubhalo(m, x, y, r3d, self.zhalo, is_subhalo, self.lens_cosmo, kwargs_profile,
                                  truncation_class, self.concentration_class, unique_tag)
        bound_mass = tnfw_subhalo.bound_mass
        npt.assert_equal(True, bound_mass/10**8 < 1)

    def test_density_mass(self):

        m = 10 ** 8
        x = 0.5
        y = 1.0
        r3d = 100
        unique_tag = 1.0
        kwargs_profile = {'evaluate_mc_at_zlens': False, 'c_scatter': False, 'c_scatter_dex': 0.2}
        is_subhalo = False
        tnfw_fieldhalo = TNFWFieldHalo(m, x, y, r3d, self.zhalo, is_subhalo, self.lens_cosmo, kwargs_profile,
                                  self.truncation_class, self.concentration_class, unique_tag)
        rho_s, rs, r200 = tnfw_fieldhalo.nfw_params
        c = tnfw_fieldhalo.c
        mtheory = 4 * np.pi * rho_s * rs ** 3 * (np.log(1 + c) - c/(1+c))
        npt.assert_almost_equal(mtheory, tnfw_fieldhalo.mass, 4)
        rmax = c * rs
        m_calculated = tnfw_fieldhalo.mass_3d(rmax)
        npt.assert_almost_equal(mtheory/m_calculated, 1.0, 6)

        tau = 2.
        tnfw_halo = TNFWFieldHalo.simple_setup(m, 0.0, 0.0, 0.6, tau, self.lens_cosmo)
        rs = tnfw_halo.nfw_params[1]
        r = np.linspace(0.001, tnfw_halo.c, 10000) * rs
        rho = tnfw_halo.density_profile_3d_lenstronomy(r)
        m_exact = np.trapezoid(4 * np.pi * rho * r ** 2, r)
        m_class = tnfw_halo.mass_3d('r200')
        npt.assert_almost_equal(m_class/ m_exact,1,3)

        tau = 1e-3
        tnfw_halo = TNFWFieldHalo.simple_setup(m, 0.0, 0.0, 0.6, tau, self.lens_cosmo)
        rs = tnfw_halo.nfw_params[1]
        r = np.linspace(0.0001, tnfw_halo.c, 100000) * rs
        rho = tnfw_halo.density_profile_3d_lenstronomy(r)
        m_exact = np.trapezoid(4 * np.pi * rho * r ** 2, r)
        m_class = tnfw_halo.mass_3d('r200')
        npt.assert_almost_equal(m_class / m_exact, 1, 3)

    def test_density_profile_2d(self):

        m = 10 ** 8
        tau = 20.0
        halo = TNFWFieldHalo.simple_setup(m, 0.0, 0.0, self.zhalo, tau, self.lens_cosmo)
        _, rs, r200 = halo.nfw_params

        # the projected density must equal the line of sight integral of the 3d density
        def sigma_los(radius):
            integrand = lambda z: halo.density_profile_3d(np.sqrt(radius ** 2 + z ** 2))
            return 2 * quad(integrand, 0.0, 100 * r200)[0]

        r = np.array([0.01, 0.1, 1.0, 5.0]) * rs
        sigma_class = halo.density_profile_2d(r)
        npt.assert_equal(len(sigma_class), len(r))
        for i, ri in enumerate(r):
            npt.assert_almost_equal(sigma_class[i] / sigma_los(ri), 1.0, 4)

        # projecting through the halo must enclose more mass than the sphere of the same radius
        r_integrate = np.logspace(-5, 0.0, 200000) * r200
        m2d = np.trapezoid(halo.density_profile_2d(r_integrate) * 2 * np.pi * r_integrate, r_integrate)
        m3d = halo.mass_3d(r200)
        npt.assert_equal(True, m2d > m3d)
        npt.assert_almost_equal(m2d / halo.mass_2d(r200), 1.0, 2)

        # the normalization must track rescale_norm
        halo_rescaled = TNFWFieldHalo.simple_setup(m, 0.0, 0.0, self.zhalo, tau, self.lens_cosmo)
        halo_rescaled._rescale_norm = 0.25
        npt.assert_allclose(halo_rescaled.density_profile_2d(r), 0.25 * sigma_class)

    def test_vmax(self):

        m = 10 ** 8
        x = 0.5
        y = 1.0
        r3d = 100
        unique_tag = 1.0
        kwargs_profile = {'evaluate_mc_at_zlens': False, 'c_scatter': False, 'c_scatter_dex': 0.2}
        is_subhalo = False
        tnfw_fieldhalo = TNFWFieldHalo(m, x, y, r3d, self.zhalo, is_subhalo, self.lens_cosmo, kwargs_profile,
                                       self.truncation_class, self.concentration_class, unique_tag)
        _, rs, r200 = tnfw_fieldhalo.nfw_params
        r = np.linspace(0.01, 20, 5000) * rs
        m_enclosed = np.array([tnfw_fieldhalo.mass_3d(ri) for ri in r])
        G = 4.3e-6
        v_circ = np.sqrt(G * m_enclosed / r)
        vmax_calc = max(v_circ)
        vmax = tnfw_fieldhalo.vmax_nfw
        npt.assert_almost_equal(vmax / vmax_calc, 1, 2)

        tnfw_subhalo = TNFWSubhalo(m, x, y, r3d, self.zhalo, is_subhalo, self.lens_cosmo, kwargs_profile,
                                       self.truncation_class, self.concentration_class, unique_tag)
        tnfw_subhalo._rescale_norm = 0.1
        _, rs, _ = tnfw_subhalo.nfw_params
        r = np.linspace(0.01, 20, 5000) * rs
        m_enclosed = np.array([tnfw_subhalo.mass_3d(ri) for ri in r])
        G = 4.3e-6
        v_circ = np.sqrt(G * m_enclosed / r)
        vmax_calc = max(v_circ)
        vmax = tnfw_subhalo.vmax_nfw
        npt.assert_almost_equal(vmax / vmax_calc, 1.0, 2)

    def test_subhalo_simple_setup(self):

        x = 0.5
        y = 1.0
        z = 0.45
        z_infall = 0.8
        mass = 10 ** 9
        f_bound = 0.3
        conc_model = ConcentrationDiemerJoyce(self.lens_cosmo.cosmo, scatter=False)
        tnfw_subhalo = TNFWSubhalo.simple_setup(mass,
                                                  f_bound,
                                                  z_infall,
                                                  x, y, z, self.lens_cosmo)
        c = conc_model.nfw_concentration(mass, z_infall)
        npt.assert_almost_equal(tnfw_subhalo.bound_mass_galacticus_definition, mass * f_bound)
        npt.assert_almost_equal(tnfw_subhalo.z_eval, z_infall)
        npt.assert_almost_equal(tnfw_subhalo.c, c)
        npt.assert_equal(tnfw_subhalo.is_subhalo, True)

        x = 0.5
        y = 1.0
        z = 0.45
        z_infall = 1.0
        mass = 10 ** 9
        f_bound = 0.025
        conc_model = ConcentrationDiemerJoyce(self.lens_cosmo.cosmo, scatter=False)
        tnfw_subhalo = TNFWSubhalo.simple_setup(mass,
                                                f_bound,
                                                z_infall,
                                                x, y, z, self.lens_cosmo)
        _ = tnfw_subhalo.profile_args
        c = conc_model.nfw_concentration(mass, z_infall)
        npt.assert_almost_equal(tnfw_subhalo.bound_mass_galacticus_definition, mass * f_bound)
        npt.assert_almost_equal(tnfw_subhalo.z_eval, z_infall)
        npt.assert_almost_equal(tnfw_subhalo.c, c)
        npt.assert_equal(tnfw_subhalo.is_subhalo, True)

        rhos, rs, r200 = tnfw_subhalo.nfw_params
        rescale_norm = tnfw_subhalo.rescale_norm
        r = np.linspace(r200/500, r200, 4000)
        rt = tnfw_subhalo.profile_args[1]
        density = tnfw_subhalo.density_profile_3d_lenstronomy(r)
        mass3d = np.trapezoid(4 * np.pi * r**2 * density, r)
        x = r/rs
        tau = rt/rs
        density = rescale_norm * rhos * tau**2 / (x * (1+x)**2) / (x**2 + tau**2)
        mass3d_analytic = np.trapezoid(4*np.pi*density * r**2, r)
        npt.assert_almost_equal(mass3d/ tnfw_subhalo.mass_3d('r200'),1, 2)
        npt.assert_almost_equal(mass3d / mass3d_analytic, 1, 2)

    def test_galacticus_bound_mass_matches_profile(self):
        # the mass loss is stochastic; bound_mass_galacticus_definition and the truncated profile must use the
        # same draw, whichever one is evaluated first
        np.random.seed(1)
        for truncation_class in [TruncationGalacticusZinfall(self.lens_cosmo, 6.0),
                                 TruncationGalacticusApproxCDM(self.lens_cosmo)]:
            for read_label_first in [True, False]:
                for unique_tag in range(10):
                    halo = TNFWSubhalo(10 ** 8, 0.0, 0.0, None, self.zhalo, True, self.lens_cosmo, {},
                                       truncation_class, self.concentration_class, unique_tag)
                    halo.set_infall_redshift(3.0)
                    if read_label_first:
                        m_bound = halo.bound_mass_galacticus_definition
                        rt = halo.profile_args[1]
                    else:
                        rt = halo.profile_args[1]
                        m_bound = halo.bound_mass_galacticus_definition
                    r_te, f_t = compute_r_te_and_f_t(m_bound, halo.mass, halo.nfw_params[2], halo.c)
                    npt.assert_almost_equal(rt / r_te, 1.0)
                    npt.assert_almost_equal(halo.rescale_norm / f_t, 1.0)

    def test_fieldhalo_simple_setup(self):

        x = 0.5
        y = 1.0
        z = 0.45
        mass = 10 ** 9
        conc_model = ConcentrationDiemerJoyce(self.lens_cosmo.cosmo, scatter=False)
        tau = 100
        tnfw_fieldhalo = TNFWFieldHalo.simple_setup(
            mass, x, y, z, tau, self.lens_cosmo,
            concentration_model='DIEMERJOYCE19'
        )
        c = conc_model.nfw_concentration(mass, z)
        npt.assert_almost_equal(tnfw_fieldhalo.c, c)
        npt.assert_almost_equal(tnfw_fieldhalo.mass, mass)
        npt.assert_almost_equal(tnfw_fieldhalo.z, z)
        npt.assert_equal(tnfw_fieldhalo.is_subhalo, False)

    def test_logarithmic_profile_slope(self):

        def exact(x, t):
            return -5 + 2 / (1 + x) + (2*t ** 2) / (t ** 2 + x ** 2)

        mass = 10 ** 8
        x = 0.0
        y = 0.0
        z = 0.5
        tau = 2.2
        halo = TNFWFieldHalo.simple_setup(mass, x, y, z, tau, self.lens_cosmo)
        rt = halo.profile_args[1]
        rs = halo.nfw_params[1]

        r = 0.8 * rs
        dlogrho_dlogr_exact = exact(r/rs, rt/rs)
        dlogrho_dlogr_numerical = halo.logarithmic_profile_slope(r)
        npt.assert_almost_equal(dlogrho_dlogr_numerical, dlogrho_dlogr_exact,2)
        npt.assert_almost_equal(dlogrho_dlogr_numerical, halo.log_profile_slope(r, rs, rt), 2)

        r_array = np.linspace(0.1, 3, 100) * rs
        dlogrho_dlogr_numerical = halo.logarithmic_profile_slope(r_array)
        dlogrho_dlogr_exact = exact(r_array/rs, rt/rs)
        npt.assert_allclose(dlogrho_dlogr_numerical, dlogrho_dlogr_exact, 2)

    def test_log_derivative_inverse(self):

        mass = 10 ** 8
        x = 0.0
        y = 0.0
        z = 0.5
        tau = 2.2
        halo = TNFWFieldHalo.simple_setup(mass, x, y, z, tau, self.lens_cosmo)
        rt = halo.profile_args[1]
        rs = halo.nfw_params[1]
        gamma_target = -2.3
        r_solution = halo.log_derivative_inverse(gamma_target, rs, rt)
        log_derivative = halo.log_profile_slope(r_solution, rs, rt)
        npt.assert_almost_equal(log_derivative, gamma_target, 5)

    def test_alphar(self):

        mass = 10 ** 8
        x = 0.0
        y = 0.0
        z = 0.5
        tau = 1000
        halo = TNFWFieldHalo.simple_setup(mass, x, y, z, tau, self.lens_cosmo)
        kwargs_lenstronomy = halo.lenstronomy_params[0][0]
        kpc_per_arcsec = self.lens_cosmo.cosmo.kpc_proper_per_asec(z)
        r_arcsec = halo.nfw_params[1] / kpc_per_arcsec
        alpha_r = halo.deflection_angle(r_arcsec)
        npt.assert_almost_equal(alpha_r, kwargs_lenstronomy['alpha_Rs'])

if __name__ == '__main__':
    pytest.main()

