# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import warnings

import numpy as np
import pytest
from easyscience import global_object
from easyscience.variable.parameter_dependency_resolver import resolve_all_parameter_dependencies

from easyimaging.sample_model.atom_site import AtomSite
from easyimaging.sample_model.atoms import Atoms
from easyimaging.sample_model.lattice import INFINITESIMAL
from easyimaging.sample_model.lattice import Lattice
from easyimaging.sample_model.lattice import LatticeError
from easyimaging.sample_model.lattice import LatticeWarning


class TestLattice:
    @pytest.fixture
    def atom_sites(self):
        return [
            AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=1.0),
            AtomSite(atom=Atoms.Fe, fract_a=0.5, fract_b=0.5, fract_c=0.5, debye_temperature=1.0),
        ]

    @pytest.fixture
    def lattice(self, atom_sites):
        return Lattice(
            length_a=1.0,
            length_b=2.0,
            length_c=3.0,
            alpha=80.0,
            beta=85.0,
            gamma=95.0,
            atom_sites=atom_sites,
            unique_name=global_object.generate_unique_name('test_lattice'),
            display_name='Test Lattice',
        )

    @pytest.fixture
    def non_standard_hcp_lattice(self):
        # A valid HCP structure, but with an origin that differs from the standard setting of space group P6_3/mmc
        atom_sites = [
            AtomSite(atom=Atoms.Mg, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=300.0),
            AtomSite(atom=Atoms.Mg, fract_a=2 / 3, fract_b=1 / 3, fract_c=0.5, debye_temperature=300.0),
        ]
        return Lattice.hexagonal(length_a=3.21, length_c=5.21, atom_sites=atom_sites)

    def test_init_valid(self, lattice, atom_sites):
        # When Then Expect
        assert lattice.length_a.value == 1.0
        assert lattice.length_b.value == 2.0
        assert lattice.length_c.value == 3.0
        assert lattice.alpha.value == 80.0
        assert lattice.beta.value == 85.0
        assert lattice.gamma.value == 95.0
        assert lattice.unique_name.startswith('test_lattice')
        assert lattice.display_name == 'Test Lattice'
        assert len(lattice.atom_sites) == 2
        assert lattice.atom_sites[0] is atom_sites[0]
        assert lattice.atom_sites[1] is atom_sites[1]
        assert lattice.spacegroup == ('P-1', 2)

    def test_init_parameter_defaults(self):
        # When
        lattice = Lattice(length_a=1.0, length_b=2.0, length_c=3.0)
        # Then Expect
        assert lattice.length_a.min == 1e-3
        assert lattice.length_b.min == 1e-3
        assert lattice.length_c.min == 1e-3
        assert lattice.length_a.unit == 'Å'
        assert lattice.length_b.unit == 'Å'
        assert lattice.length_c.unit == 'Å'
        assert lattice.alpha.min == INFINITESIMAL
        assert lattice.alpha.max == 180 - INFINITESIMAL
        assert lattice.alpha.unit == 'deg'
        assert lattice.beta.min == INFINITESIMAL
        assert lattice.beta.max == 180 - INFINITESIMAL
        assert lattice.beta.unit == 'deg'
        assert lattice.gamma.min == INFINITESIMAL
        assert lattice.gamma.max == 180 - INFINITESIMAL
        assert lattice.gamma.unit == 'deg'

    def test_init_default_angles(self):
        # When Then
        lattice = Lattice(length_a=1.0, length_b=2.0, length_c=3.0)
        # Expect
        assert lattice.alpha.value == 90.0
        assert lattice.beta.value == 90.0
        assert lattice.gamma.value == 90.0

    def test_init_default_unique_name(self, atom_sites):
        # When
        lattice = Lattice(length_a=1.0, length_b=1.0, length_c=1.0, atom_sites=atom_sites)
        # Then
        unique_name = lattice.unique_name
        # Expect
        assert lattice.unique_name.startswith('Lattice')
        assert lattice.display_name == lattice.unique_name
        assert lattice.alpha.unique_name.startswith(unique_name + '_angle_alpha')
        assert lattice.beta.unique_name.startswith(unique_name + '_angle_beta')
        assert lattice.gamma.unique_name.startswith(unique_name + '_angle_gamma')
        assert lattice.length_a.unique_name.startswith(unique_name + '_length_a')
        assert lattice.length_b.unique_name.startswith(unique_name + '_length_b')
        assert lattice.length_c.unique_name.startswith(unique_name + '_length_c')

    def test_init_no_atom_sites_is_empty(self):
        # When Then
        lattice = Lattice(length_a=1.0, length_b=1.0, length_c=1.0)
        # Expect
        assert len(lattice.atom_sites) == 0

    @pytest.mark.parametrize(
        'length_a, length_b, length_c, invalid_axis',
        [
            (0.0, 1.0, 1.0, 'a'),
            (1.0, 0.0, 1.0, 'b'),
            (1.0, 1.0, -1.0, 'c'),
            (float('nan'), 1.0, 1.0, 'a'),
            (1.0, float('inf'), 1.0, 'b'),
            (1.0, 1.0, float('-inf'), 'c'),
        ],
        ids=['a', 'b', 'c', 'a_nan', 'b_inf', 'c_minus_inf'],
    )
    def test_init_invalid_lengths(self, length_a, length_b, length_c, invalid_axis):
        # When Then Expect
        with pytest.raises(ValueError, match=f'Lattice length_{invalid_axis} must be positive and finite.'):
            Lattice(length_a=length_a, length_b=length_b, length_c=length_c)

    @pytest.mark.parametrize('axis', ['a', 'b', 'c'])
    @pytest.mark.parametrize(
        'invalid_value',
        ['1.0', None, [1.0], True, np.True_],
        ids=['string', 'none', 'list', 'bool', 'numpy_bool'],
    )
    def test_init_invalid_length_type(self, axis, invalid_value):
        # When
        kwargs = dict(length_a=1.0, length_b=1.0, length_c=1.0)
        kwargs[f'length_{axis}'] = invalid_value
        # Then Expect
        with pytest.raises(TypeError, match=f'Lattice length_{axis} must be a numeric value'):
            Lattice(**kwargs)

    @pytest.mark.parametrize(
        'alpha, beta, gamma, invalid_name',
        [
            (0.0, 90.0, 90.0, 'alpha'),
            (180.0, 90.0, 90.0, 'alpha'),
            (90.0, -10.0, 90.0, 'beta'),
            (90.0, 90.0, 200.0, 'gamma'),
            (float('nan'), 90.0, 90.0, 'alpha'),
            (90.0, float('inf'), 90.0, 'beta'),
            (90.0, 90.0, float('-inf'), 'gamma'),
        ],
        ids=['alpha_low', 'alpha_high', 'beta', 'gamma', 'alpha_nan', 'beta_inf', 'gamma_minus_inf'],
    )
    def test_init_invalid_angles(self, alpha, beta, gamma, invalid_name):
        # When Then Expect
        with pytest.raises(ValueError, match=f'Lattice angle {invalid_name} must be between 0 and 180 degrees.'):
            Lattice(length_a=1.0, length_b=1.0, length_c=1.0, alpha=alpha, beta=beta, gamma=gamma)

    @pytest.mark.parametrize('name', ['alpha', 'beta', 'gamma'])
    @pytest.mark.parametrize(
        'invalid_value',
        ['90.0', None, [90.0], False, np.False_],
        ids=['string', 'none', 'list', 'bool', 'numpy_bool'],
    )
    def test_init_invalid_angle_type(self, name, invalid_value):
        # When
        kwargs = dict(length_a=1.0, length_b=1.0, length_c=1.0, alpha=90.0, beta=90.0, gamma=90.0)
        kwargs[name] = invalid_value
        # Then Expect
        with pytest.raises(TypeError, match=f'Lattice angle {name} must be a numeric value'):
            Lattice(**kwargs)

    @pytest.mark.parametrize('atom_sites', ['not_a_list', ['not_an_atom_site']], ids=['not_a_list', 'not_an_atom_site'])
    def test_init_invalid_atom_sites_type(self, atom_sites):
        # When Then Expect
        with pytest.raises(TypeError, match='atom_sites must be a sequence of AtomSite objects.'):
            Lattice(length_a=1.0, length_b=1.0, length_c=1.0, atom_sites=atom_sites)

    def test_init_accepts_atom_sites_tuple(self, atom_sites):
        # When Then
        lattice = Lattice(length_a=1.0, length_b=1.0, length_c=1.0, atom_sites=tuple(atom_sites))
        # Expect
        assert len(lattice.atom_sites) == 2
        assert all(new_site is site for new_site, site in zip(lattice.atom_sites, atom_sites))

    def test_init_accepts_atom_sites_of_other_lattice(self, atom_sites):
        # When
        other_lattice = Lattice(length_a=1.0, length_b=1.0, length_c=1.0, atom_sites=atom_sites)
        # Then
        lattice = Lattice(length_a=2.0, length_b=2.0, length_c=2.0, atom_sites=other_lattice.atom_sites)
        # Expect
        assert len(lattice.atom_sites) == 2
        assert all(new_site is site for new_site, site in zip(lattice.atom_sites, atom_sites))
        assert lattice.atom_sites is not other_lattice.atom_sites

    def test_init_accepts_numpy_scalars(self):
        # When
        lattice = Lattice(
            length_a=np.float32(2.5),
            length_b=np.int64(3),
            length_c=np.float64(4.0),
            alpha=np.float32(80.0),
            beta=np.int64(90),
            gamma=np.float64(100.0),
        )
        # Then Expect
        assert (lattice.length_a.value, lattice.length_b.value, lattice.length_c.value) == (2.5, 3.0, 4.0)
        assert (lattice.alpha.value, lattice.beta.value, lattice.gamma.value) == (80.0, 90.0, 100.0)

    def test_cubic_valid(self):
        # When
        lattice = Lattice.cubic(length_a=3.0)
        # Then Expect
        assert lattice.length_a.value == 3.0
        assert lattice.length_b.value == 3.0
        assert lattice.length_c.value == 3.0
        assert lattice.alpha.value == 90.0
        assert lattice.beta.value == 90.0
        assert lattice.gamma.value == 90.0
        assert lattice.unique_name.startswith('CubicLattice')

    def test_cubic_length_b_and_c_track_length_a(self):
        # When
        lattice = Lattice.cubic(length_a=3.0)
        # Then
        lattice.length_a = 5.0
        # Expect
        assert lattice.length_b.value == 5.0
        assert lattice.length_c.value == 5.0

    def test_cubic_with_atom_sites(self, atom_sites):
        # When
        lattice = Lattice.cubic(length_a=3.0, atom_sites=[atom_sites[0]])
        # Then Expect
        assert len(lattice.atom_sites) == 1
        assert lattice.spacegroup == ('Pm-3m', 221)

    @pytest.mark.parametrize('invalid_value', [0.0, float('nan'), float('inf')], ids=['zero', 'nan', 'inf'])
    def test_cubic_invalid_length_value(self, invalid_value):
        # When Then Expect
        with pytest.raises(ValueError, match='Lattice length_a must be positive and finite.'):
            Lattice.cubic(length_a=invalid_value)

    @pytest.mark.parametrize('invalid_value', ['3.0', True], ids=['string', 'bool'])
    def test_cubic_invalid_length_type(self, invalid_value):
        # When Then Expect
        with pytest.raises(TypeError, match='Lattice length_a must be a numeric value'):
            Lattice.cubic(length_a=invalid_value)

    def test_hexagonal_valid(self):
        # When
        lattice = Lattice.hexagonal(length_a=2.0, length_c=4.0)
        # Then Expect
        assert lattice.length_a.value == 2.0
        assert lattice.length_b.value == 2.0
        assert lattice.length_c.value == 4.0
        assert lattice.alpha.value == 90.0
        assert lattice.beta.value == 90.0
        assert lattice.gamma.value == 120.0
        assert lattice.unique_name.startswith('HexagonalLattice')

    def test_hexagonal_with_atoms(self, atom_sites):
        # When
        lattice = Lattice.hexagonal(length_a=2.0, length_c=4.0, atom_sites=[atom_sites[0]])
        # Then Expect
        assert len(lattice.atom_sites) == 1
        assert lattice.spacegroup == ('P6/mmm', 191)

    def test_hexagonal_length_b_tracks_length_a_only(self):
        # When
        lattice = Lattice.hexagonal(length_a=2.0, length_c=4.0)
        # Then
        lattice.length_a = 6.0
        lattice.length_c = 5.0
        # Expect
        assert lattice.length_b.value == 6.0
        assert lattice.length_c.value == 5.0

    @pytest.mark.parametrize('invalid_value', [0.0, float('nan'), float('inf')], ids=['zero', 'nan', 'inf'])
    def test_hexagonal_invalid_length_value(self, invalid_value):
        # When Then Expect
        with pytest.raises(ValueError, match='Lattice length_c must be positive and finite.'):
            Lattice.hexagonal(length_a=1.0, length_c=invalid_value)

    @pytest.mark.parametrize('axis', ['a', 'c'])
    def test_hexagonal_invalid_length_type(self, axis):
        # When
        kwargs = dict(length_a=1.0, length_c=1.0)
        kwargs[f'length_{axis}'] = '1.0'
        # Then Expect
        with pytest.raises(TypeError, match=f'Lattice length_{axis} must be a numeric value'):
            Lattice.hexagonal(**kwargs)

    def test_unique_name_setter(self):
        # When
        lattice = Lattice(length_a=1.0, length_b=1.0, length_c=1.0)
        old_unique_name = lattice.unique_name
        new_unique_name = global_object.generate_unique_name('renamed_lattice')
        # Then
        lattice.unique_name = new_unique_name
        # Expect
        assert lattice.unique_name == new_unique_name
        assert global_object.registry[new_unique_name] is lattice
        assert old_unique_name not in global_object.registry
        assert lattice.display_name == new_unique_name
        assert lattice.to_dict()['unique_name'] == new_unique_name

    def test_display_name_setter(self):
        # When
        lattice = Lattice(length_a=1.0, length_b=1.0, length_c=1.0)
        other = Lattice(length_a=1.0, length_b=1.0, length_c=1.0)
        unique_name = lattice.unique_name
        # Then
        lattice.display_name = 'Pretty name'
        other.display_name = 'Pretty name'
        # Expect
        assert lattice.display_name == 'Pretty name'
        assert other.display_name == 'Pretty name'
        assert lattice.unique_name == unique_name

    @pytest.mark.parametrize('attribute', ['length_a', 'length_b', 'length_c'])
    @pytest.mark.parametrize('value', [9.0, np.float32(9.0), np.int64(9)], ids=['float', 'float32', 'int64'])
    def test_length_setter_valid(self, lattice, attribute, value):
        # When Then
        setattr(lattice, attribute, value)
        # Expect
        assert getattr(lattice, attribute).value == 9.0

    @pytest.mark.parametrize(
        'invalid_value',
        [0.0, -1.0, float('nan'), float('inf'), float('-inf')],
        ids=['zero', 'negative', 'nan', 'inf', 'minus_inf'],
    )
    @pytest.mark.parametrize('attribute', ['length_a', 'length_b', 'length_c'])
    def test_length_setter_invalid(self, lattice, attribute, invalid_value):
        # When
        axis = attribute[-1]
        original_value = getattr(lattice, attribute).value
        # Then Expect
        with pytest.raises(ValueError, match=f'Lattice length_{axis} must be positive and finite.'):
            setattr(lattice, attribute, invalid_value)
        assert getattr(lattice, attribute).value == original_value

    @pytest.mark.parametrize(
        'invalid_value',
        ['9.0', None, [9.0], True, np.True_],
        ids=['string', 'none', 'list', 'bool', 'numpy_bool'],
    )
    @pytest.mark.parametrize('attribute', ['length_a', 'length_b', 'length_c'])
    def test_length_setter_invalid_type(self, lattice, attribute, invalid_value):
        # When
        axis = attribute[-1]
        # Then Expect
        with pytest.raises(TypeError, match=f'Lattice length_{axis} must be a numeric value'):
            setattr(lattice, attribute, invalid_value)

    @pytest.mark.parametrize('attribute', ['alpha', 'beta', 'gamma'])
    @pytest.mark.parametrize('value', [100.0, np.float32(100.0), np.int64(100)], ids=['float', 'float32', 'int64'])
    def test_angle_setter_valid(self, lattice, attribute, value):
        # When Then
        setattr(lattice, attribute, value)
        # Expect
        assert getattr(lattice, attribute).value == 100.0

    @pytest.mark.parametrize('attribute', ['alpha', 'beta', 'gamma'])
    @pytest.mark.parametrize(
        'invalid_value',
        [0.0, 180.0, 250.0, float('nan'), float('inf'), float('-inf')],
        ids=['zero', '180', '250', 'nan', 'inf', 'minus_inf'],
    )
    def test_angle_setter_invalid(self, lattice, attribute, invalid_value):
        # When Then Expect
        with pytest.raises(ValueError, match=f'Lattice angle {attribute} must be between 0 and 180 degrees.'):
            setattr(lattice, attribute, invalid_value)

    @pytest.mark.parametrize('attribute', ['alpha', 'beta', 'gamma'])
    @pytest.mark.parametrize(
        'invalid_value',
        ['100.0', None, [100.0], False, np.True_],
        ids=['string', 'none', 'list', 'bool', 'numpy_bool'],
    )
    def test_angle_setter_invalid_type(self, lattice, attribute, invalid_value):
        # When Then Expect
        with pytest.raises(TypeError, match=f'Lattice angle {attribute} must be a numeric value'):
            setattr(lattice, attribute, invalid_value)

    def test_from_dict_roundtrip(self, lattice):
        # When
        dict_repr = lattice.to_dict()
        # Then
        global_object.registry.clear()
        new_instance = Lattice.from_dict(dict_repr)
        new_dict = new_instance.to_dict()
        # Expect
        assert new_dict == dict_repr

    def test_cubic_fittable_parameters_only_include_length_a(self):
        # When
        lattice = Lattice.cubic(length_a=3.0)
        # Then
        fittable_parameters = lattice.get_fittable_parameters()
        # Expect
        assert len(fittable_parameters) == 1
        assert fittable_parameters[0] is lattice.length_a

    def test_hexagonal_fittable_parameters_only_include_length_a_and_c(self):
        # When
        lattice = Lattice.hexagonal(length_a=2.0, length_c=4.0)
        # Then
        fittable_parameters = lattice.get_fittable_parameters()
        # Expect
        assert len(fittable_parameters) == 2
        assert any(parameter is lattice.length_a for parameter in fittable_parameters)
        assert any(parameter is lattice.length_c for parameter in fittable_parameters)

    @pytest.mark.parametrize(
        'constructor_kwargs', [{'length_a': 3.0}, {'length_a': 2.0, 'length_c': 4.0}], ids=['cubic', 'hexagonal']
    )
    @pytest.mark.parametrize('attribute', ['alpha', 'beta', 'gamma'])
    def test_symmetry_constructors_lock_angles(self, constructor_kwargs, attribute):
        # When
        constructor = Lattice.hexagonal if 'length_c' in constructor_kwargs else Lattice.cubic
        lattice = constructor(**constructor_kwargs)
        original_value = getattr(lattice, attribute).value
        # Then Expect
        assert not getattr(lattice, attribute).independent
        with pytest.raises(AttributeError, match='This is a dependent parameter'):
            setattr(lattice, attribute, 100.0)
        assert getattr(lattice, attribute).value == original_value

    def test_spacegroup_updates_with_lattice_angles(self):
        # When
        site = AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=1.0)
        lattice = Lattice(length_a=3.0, length_b=3.0, length_c=5.0, atom_sites=[site])
        assert lattice.spacegroup == ('P4/mmm', 123)
        # Then
        lattice.gamma = 120.0
        # Expect
        assert lattice.spacegroup == ('P6/mmm', 191)

    def test_spacegroup_updates_with_atomic_species(self, atom_sites):
        # When
        lattice = Lattice.cubic(length_a=3.0, atom_sites=atom_sites)
        assert lattice.spacegroup == ('Im-3m', 229)
        # Then
        lattice.atom_sites[1].atom = Atoms.Cu
        # Expect
        assert lattice.spacegroup == ('Pm-3m', 221)

    def test_spacegroup_no_atom_sites_raises(self):
        # When
        lattice = Lattice.cubic(length_a=3.0)
        # Then Expect
        with pytest.raises(LatticeError, match='Lattice must have at least one atom site to be a valid crystal structure.'):
            lattice.spacegroup

    # NCrystal sets `spglib.error.OLD_ERROR_HANDLING = False` globally the first time it builds a material. With the old
    # handling spglib returns None on failure, with the new handling it raises. Test both scenarios.
    @pytest.mark.parametrize('old_error_handling', [True, False], ids=['spglib_returns_none', 'spglib_raises'])
    @pytest.mark.parametrize(
        'method',
        [
            lambda lattice: lattice.spacegroup,
            lambda lattice: lattice.standardize_positions(),
            lambda lattice: lattice.display(),
        ],  # The three methods which uses _validate_lattice, tested through the public API.
        ids=['spacegroup', 'standardize_positions', 'display'],
    )
    def test_overlapping_atom_sites_raises(self, method, old_error_handling, monkeypatch):
        # When
        monkeypatch.setattr('spglib.error.OLD_ERROR_HANDLING', old_error_handling)
        atom_sites = [
            AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=300.0),
            AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=300.0),
        ]
        lattice = Lattice.cubic(length_a=3.0, atom_sites=atom_sites)
        # Then Expect
        with pytest.raises(LatticeError, match='Invalid lattice structure'):  # spglib cannot determine the symmetry
            method(lattice)

    @pytest.mark.parametrize(
        'method',
        [
            lambda lattice: lattice.spacegroup,
            lambda lattice: lattice.standardize_positions(),
            lambda lattice: lattice.display(),
        ],  # The three methods which uses _validate_lattice, tested through the public API.
        ids=['spacegroup', 'standardize_positions', 'display'],
    )
    def test_invalid_lattice_angles_raises(self, method):
        # When
        atom_sites = [
            AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=300.0),
            AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.5, debye_temperature=300.0),
        ]
        lattice = Lattice(
            length_a=3.0, length_b=3.0, length_c=3.0, alpha=120.0, beta=120.0, gamma=140.0, atom_sites=atom_sites
        )
        # Then Expect
        with pytest.raises(LatticeError, match='Invalid lattice structure'):  # spglib cannot determine the symmetry
            method(lattice)

    def test_spacegroup_non_standardized_positions_warns(self, non_standard_hcp_lattice):
        # When Then
        with pytest.warns(LatticeWarning, match='do not match the standardized positions'):
            spacegroup = non_standard_hcp_lattice.spacegroup
        # Expect
        assert spacegroup == ('P6_3/mmc', 194)

    def test_display_non_standardized_positions_warns(self, non_standard_hcp_lattice):
        # When Then
        with pytest.warns(LatticeWarning, match='do not match the standardized positions'):
            view = non_standard_hcp_lattice.display()
        # Expect
        assert view.page.count('"element": "Mg"') > 0  # The lattice is still displayed

    def test_spacegroup_standardized_positions_does_not_warn(self, atom_sites):
        # When
        lattice = Lattice.cubic(length_a=3.0, atom_sites=atom_sites)
        # Then Expect
        with warnings.catch_warnings():
            warnings.simplefilter('error', category=LatticeWarning)
            lattice.spacegroup

    def test_standardize_positions(self, non_standard_hcp_lattice):
        # When
        lattice = non_standard_hcp_lattice
        # Then
        lattice.standardize_positions()
        spacegroup = lattice.spacegroup
        # Expect
        positions = sorted(
            (round(site.fract_a.value, 6), round(site.fract_b.value, 6), round(site.fract_c.value, 6))
            for site in lattice.atom_sites
        )
        assert positions == sorted([(round(1 / 3, 6), round(2 / 3, 6), 0.25), (round(2 / 3, 6), round(1 / 3, 6), 0.75)])
        assert spacegroup == ('P6_3/mmc', 194)

    def test_standardize_positions_does_not_warn(self, non_standard_hcp_lattice):
        # When Then Expect
        with warnings.catch_warnings():
            warnings.simplefilter('error', category=LatticeWarning)
            non_standard_hcp_lattice.standardize_positions()  # Fixing the positions should not warn about them

    def test_standardize_positions_already_standard_is_unchanged(self, atom_sites):
        # When
        lattice = Lattice.cubic(length_a=3.0, atom_sites=atom_sites)
        # Then
        lattice.standardize_positions()
        # Expect
        assert [(site.fract_a.value, site.fract_b.value, site.fract_c.value) for site in lattice.atom_sites] == [
            (0.0, 0.0, 0.0),
            (0.5, 0.5, 0.5),
        ]

    def test_standardize_positions_dependent_parameter_raises(self, non_standard_hcp_lattice):
        # When
        lattice = non_standard_hcp_lattice
        first_site, second_site = lattice.atom_sites
        original_positions = [(site.fract_a.value, site.fract_b.value, site.fract_c.value) for site in lattice.atom_sites]
        # Then
        # 'fract_c + 0.5' keeps the value at 0.5, so the structure (and its shift along c) is unchanged
        second_site.fract_c.make_dependent_on('fract_c + 0.5', {'fract_c': first_site.fract_c})
        with pytest.raises(
            LatticeError, match='Cannot standardize lattice due to the `fract_c` coordinate of .* dependent parameter'
        ):
            lattice.standardize_positions()
        # Expect
        positions = [(site.fract_a.value, site.fract_b.value, site.fract_c.value) for site in lattice.atom_sites]
        assert positions == original_positions

    def test_standardize_positions_dependent_parameter_not_shifted_dont_raise(self):
        # When
        # A valid HCP structure, whose origin only differs from the standard setting of P6_3/mmc in the ab-plane
        first_site = AtomSite(atom=Atoms.Mg, fract_a=0.0, fract_b=0.0, fract_c=0.25, debye_temperature=300.0)
        second_site = AtomSite(atom=Atoms.Mg, fract_a=1 / 3, fract_b=2 / 3, fract_c=0.75, debye_temperature=300.0)
        lattice = Lattice.hexagonal(length_a=3.21, length_c=5.21, atom_sites=[first_site, second_site])
        second_site.fract_c.make_dependent_on('fract_c + 0.5', {'fract_c': first_site.fract_c})
        # Then
        lattice.standardize_positions()
        # Expect
        positions = [(site.fract_a.value, site.fract_b.value, site.fract_c.value) for site in lattice.atom_sites]
        assert positions == [pytest.approx((1 / 3, 2 / 3, 0.25)), pytest.approx((2 / 3, 1 / 3, 0.75))]
        with warnings.catch_warnings():
            warnings.simplefilter('error', category=LatticeWarning)
            assert lattice.spacegroup == ('P6_3/mmc', 194)
        assert not second_site.fract_c.independent
        first_site.fract_c = 0.2
        assert second_site.fract_c.value == pytest.approx(0.7)  # The dependency still works

    def test_standardize_positions_no_atom_sites_raises(self):
        # When
        lattice = Lattice.cubic(length_a=3.0)
        # Then Expect
        with pytest.raises(LatticeError, match='at least one atom site'):
            lattice.standardize_positions()

    def test_display(self, atom_sites):
        # When
        lattice = Lattice.cubic(length_a=3.0, atom_sites=atom_sites)
        # Then
        view = lattice.display()
        # Expect
        assert view._repr_html_().startswith('<iframe')
        assert view.page.count('"element": "Fe"') == 9  # 8 corner atoms and 1 body-centre atom

    def test_display_no_atom_sites_raises(self):
        # When
        lattice = Lattice.cubic(length_a=3.0)
        # Then Expect
        with pytest.raises(LatticeError, match='at least one atom site'):
            lattice.display()

    def test_display_with_mixed_length_units(self, atom_sites):
        # When
        lattice = Lattice(length_a=3.0, length_b=3.0, length_c=3.0, atom_sites=atom_sites)
        expected_page = lattice.display().page
        # Then
        lattice.length_a.convert_unit('nm')
        lattice.length_b.convert_unit('pm')
        lattice.length_c.convert_unit('mm')
        lattice.alpha.convert_unit('rad')
        lattice.gamma.convert_unit('rad')
        page = lattice.display().page
        # Expect
        assert page == expected_page

    def test_lattice_vectors_shape_and_orientation(self, lattice):
        # When Then
        vectors = lattice.lattice_vectors
        # Expect
        assert len(vectors) == 3
        assert all(len(vector) == 3 for vector in vectors)
        vector_a, vector_b, vector_c = np.array(vectors)
        assert vector_a[1] == 0.0 and vector_a[2] == 0.0  # a points along x
        assert vector_b[2] == 0.0  # b lies in the xy-plane

    def test_lattice_vectors_lengths_and_angles(self, lattice):
        # When Then
        vector_a, vector_b, vector_c = np.array(lattice.lattice_vectors)

        def angle_between(vector_1, vector_2):
            cosine = np.dot(vector_1, vector_2) / (np.linalg.norm(vector_1) * np.linalg.norm(vector_2))
            return np.degrees(np.arccos(cosine))

        # Expect
        assert np.allclose([np.linalg.norm(v) for v in (vector_a, vector_b, vector_c)], [1.0, 2.0, 3.0])
        assert np.isclose(angle_between(vector_b, vector_c), 80.0)  # alpha
        assert np.isclose(angle_between(vector_a, vector_c), 85.0)  # beta
        assert np.isclose(angle_between(vector_a, vector_b), 95.0)  # gamma

    def test_lattice_vectors_cubic(self):
        # When
        lattice = Lattice.cubic(length_a=3.0)
        # Then
        vectors = lattice.lattice_vectors
        # Expect
        assert np.allclose(vectors, [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]])

    def test_lattice_vectors_hexagonal(self):
        # When
        lattice = Lattice.hexagonal(length_a=2.0, length_c=4.0)
        # Then
        vectors = lattice.lattice_vectors
        # Expect
        assert np.allclose(vectors, [[2.0, 0.0, 0.0], [-1.0, np.sqrt(3), 0.0], [0.0, 0.0, 4.0]])

    def test_lattice_vectors_follow_parameter_changes(self, lattice):
        # When
        lattice.length_b = 5.0
        lattice.gamma = 120.0
        # Then
        vector_b = lattice.lattice_vectors[1]
        # Expect
        assert np.allclose(vector_b, [-2.5, 5.0 * np.sqrt(3) / 2, 0.0])

    def test_lattice_vectors_are_independent_of_units(self, lattice):
        # When
        expected_vectors = lattice.lattice_vectors
        lattice.length_a.convert_unit('nm')
        lattice.length_b.convert_unit('pm')
        lattice.length_c.convert_unit('mm')
        lattice.alpha.convert_unit('rad')
        lattice.gamma.convert_unit('rad')
        # Then
        vectors = lattice.lattice_vectors
        # Expect
        assert lattice.length_a.unit == 'nm'
        assert lattice.length_b.unit == 'pm'
        assert lattice.length_c.unit == 'mm'
        assert lattice.alpha.unit == 'rad'
        assert lattice.beta.unit == 'deg'
        assert lattice.gamma.unit == 'rad'
        assert np.allclose(vectors, expected_vectors)

    def test_spacegroup_with_mixed_length_units(self, atom_sites):
        # When
        lattice = Lattice(length_a=3.0, length_b=3.0, length_c=3.0, atom_sites=atom_sites)
        original_spacegroup = lattice.spacegroup
        # Then
        lattice.length_a.convert_unit('nm')
        lattice.length_b.convert_unit('pm')
        lattice.length_c.convert_unit('mm')
        lattice.alpha.convert_unit('rad')
        lattice.gamma.convert_unit('rad')
        spacegroup = lattice.spacegroup
        # Expect
        assert spacegroup == original_spacegroup

    def test_get_all_variables_contains_lattice_and_atom_site_variables(self, lattice, atom_sites):
        # When
        expected = [lattice.length_a, lattice.length_b, lattice.length_c, lattice.alpha, lattice.beta, lattice.gamma]
        for site in atom_sites:
            expected += site.get_all_variables()
        # Then
        variables = lattice.get_all_variables()
        # Expect
        assert sorted(map(id, variables)) == sorted(map(id, expected))

    def test_get_all_variables_no_atom_sites(self):
        # When
        lattice = Lattice.cubic(length_a=3.0)
        # Then
        variables = lattice.get_all_variables()
        # Expect
        expected = [lattice.length_a, lattice.length_b, lattice.length_c, lattice.alpha, lattice.beta, lattice.gamma]
        assert sorted(map(id, variables)) == sorted(map(id, expected))

    def test_to_dict_without_symmetry_constructor_has_no_angle_lock(self, lattice):
        # When Then
        dict_repr = lattice.to_dict()
        # Expect
        assert 'angle_lock' not in dict_repr
        assert dict_repr['unique_name'] == lattice.unique_name
        assert dict_repr['display_name'] == 'Test Lattice'
        assert dict_repr['length_a']['value'] == 1.0
        assert dict_repr['gamma']['value'] == 95.0
        assert len(dict_repr['atom_sites']['data']) == 2

    @pytest.mark.parametrize(
        'constructor_kwargs', [{'length_a': 3.0}, {'length_a': 2.0, 'length_c': 4.0}], ids=['cubic', 'hexagonal']
    )
    def test_to_dict_with_symmetry_constructor_has_angle_lock(self, constructor_kwargs):
        # When
        constructor = Lattice.hexagonal if 'length_c' in constructor_kwargs else Lattice.cubic
        lattice = constructor(**constructor_kwargs)
        # Then
        dict_repr = lattice.to_dict()
        # Expect
        assert dict_repr['angle_lock']['value'] == 90.0

    def test_to_dict_skip_parameter(self, lattice):
        # When Then
        dict_repr = lattice.to_dict(skip=['unique_name', 'alpha'])
        # Expect
        assert 'unique_name' not in dict_repr
        assert 'alpha' not in dict_repr
        assert 'beta' in dict_repr

    def test_from_dict(self, lattice):
        # When
        dict_repr = lattice.to_dict()
        global_object.registry.clear()
        # Then
        new_lattice = Lattice.from_dict(dict_repr)
        # Expect
        assert new_lattice.unique_name == lattice.unique_name
        assert new_lattice.display_name == 'Test Lattice'
        assert new_lattice.length_a.value == 1.0
        assert new_lattice.length_b.value == 2.0
        assert new_lattice.length_c.value == 3.0
        assert new_lattice.alpha.value == 80.0
        assert new_lattice.beta.value == 85.0
        assert new_lattice.gamma.value == 95.0
        assert len(new_lattice.get_fittable_parameters()) == 6 + 4 * 2
        assert len(new_lattice.atom_sites) == 2
        assert all(isinstance(site, AtomSite) for site in new_lattice.atom_sites)
        assert [site.fract_a.value for site in new_lattice.atom_sites] == [0.0, 0.5]

    def test_from_dict_cubic_keeps_lengths_and_angles_locked(self, atom_sites):
        # When
        dict_repr = Lattice.cubic(length_a=3.0, atom_sites=atom_sites).to_dict()
        global_object.registry.clear()
        # Then
        new_lattice = Lattice.from_dict(dict_repr)
        resolve_all_parameter_dependencies(new_lattice)
        new_lattice.length_a = 5.0
        # Expect
        assert new_lattice.length_b.value == 5.0
        assert new_lattice.length_c.value == 5.0
        assert new_lattice.alpha.value == 90.0
        assert new_lattice.beta.value == 90.0
        assert new_lattice.gamma.value == 90.0
        assert len(new_lattice.atom_sites) == 2
        fittable_parameters = new_lattice.get_fittable_parameters()
        assert len(fittable_parameters) == 2 * 4 + 1  # 2 atom sites each with 4 fittable parameters + 1 for length_a
        assert new_lattice.length_a in fittable_parameters
        with pytest.raises(AttributeError):
            new_lattice.length_b = 6.0
        with pytest.raises(AttributeError):
            new_lattice.alpha = 100.0

    def test_from_dict_hexagonal_keeps_lengths_and_angles_locked(self):
        # When
        dict_repr = Lattice.hexagonal(length_a=2.0, length_c=4.0).to_dict()
        global_object.registry.clear()
        # Then
        new_lattice = Lattice.from_dict(dict_repr)
        resolve_all_parameter_dependencies(new_lattice)
        new_lattice.length_a = 6.0
        # Expect
        assert new_lattice.length_b.value == 6.0
        assert new_lattice.length_c.value == 4.0
        assert new_lattice.alpha.value == 90.0
        assert new_lattice.beta.value == 90.0
        assert new_lattice.gamma.value == 120.0
        fittable_parameters = new_lattice.get_fittable_parameters()
        assert len(fittable_parameters) == 2  # length_a and length_c are fittable
        assert new_lattice.length_a in fittable_parameters
        assert new_lattice.length_c in fittable_parameters
        with pytest.raises(AttributeError):
            new_lattice.length_b = 7.0
        with pytest.raises(AttributeError):
            new_lattice.gamma = 100.0

    def test_from_dict_invalid_type(self):
        # When Then Expect
        with pytest.raises(TypeError, match='Expected a dictionary. Got str'):
            Lattice.from_dict('not_a_dict')
