# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import plopp as pp
import pytest
import scipp as sc
from easyscience import global_object
from scipp import UnitError

from easyimaging.sample_model import Atoms
from easyimaging.sample_model import AtomSite
from easyimaging.sample_model import Lattice
from easyimaging.sample_model import SampleModel
from easyimaging.sample_model import SampleProperties
from easyimaging.sample_model.crystals import body_centered_cubic
from easyimaging.sample_model.crystals import face_centered_cubic
from easyimaging.sample_model.crystals import hexagonal_close_packed
from easyimaging.sample_model.crystals import zincblende
from easyimaging.sample_model.lattice import LatticeError
from easyimaging.sample_model.lattice import LatticeWarning

IRON_LENGTH_A = 2.87


class TestSampleModel:
    @pytest.fixture
    def lattice(self):
        return body_centered_cubic(length_a=IRON_LENGTH_A, atom=Atoms.Fe, debye_temperature=400.0)

    @pytest.fixture
    def sample_properties(self):
        return SampleProperties(sample_thickness=1.0, temperature=300.0)

    @pytest.fixture
    def sample_model(self, lattice, sample_properties):
        return SampleModel(lattice=lattice, sample_properties=sample_properties)

    @pytest.fixture
    def non_standard_hcp_lattice(self):
        # A valid HCP structure, but with an origin that differs from the standard setting of space group P6_3/mmc
        atom_sites = [
            AtomSite(atom=Atoms.Mg, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=300.0),
            AtomSite(atom=Atoms.Mg, fract_a=2 / 3, fract_b=1 / 3, fract_c=0.5, debye_temperature=300.0),
        ]
        return Lattice.hexagonal(length_a=3.21, length_c=5.21, atom_sites=atom_sites)

    @pytest.fixture(autouse=True)
    def close_figures(self):
        """
        Force closing all figures after each test case.
        Otherwise, the figures consume a lot of memory and matplotlib complains.
        """
        yield
        plt.close('all')

    @pytest.fixture
    def plot_setup(self, monkeypatch):
        matplotlib.rcdefaults()
        pp.backends.reset()

        # Sets an interactive backend to Matplotlib for testing.
        matplotlib.use('module://ipympl.backend_nbagg')
        pp.backends['2d'] = 'matplotlib'
        monkeypatch.setattr('easyimaging.sample_model.sample_model._is_notebook', lambda: True)

    # Initialization and properties

    def test_init_valid(self, lattice, sample_properties):
        # When Then
        sample_model = SampleModel(
            lattice=lattice,
            sample_properties=sample_properties,
            unique_name=global_object.generate_unique_name('test_sample_model'),
            display_name='Test Sample Model',
        )
        # Expect
        assert sample_model.lattice is lattice
        assert sample_model.sample_properties is sample_properties
        assert sample_model.unique_name.startswith('test_sample_model')
        assert sample_model.display_name == 'Test Sample Model'

    def test_init_default_unique_name(self, sample_model):
        # When Then Expect
        assert sample_model.unique_name.startswith('SampleModel')
        assert sample_model.display_name == sample_model.unique_name

    @pytest.mark.parametrize('invalid_lattice', [None, 'Fe', 2.87], ids=['none', 'string', 'float'])
    def test_init_invalid_lattice(self, invalid_lattice, sample_properties):
        # When Then Expect
        with pytest.raises(TypeError, match='lattice must be an instance of Lattice'):
            SampleModel(lattice=invalid_lattice, sample_properties=sample_properties)

    @pytest.mark.parametrize('invalid_sample_properties', [None, 'thick', 1.0], ids=['none', 'string', 'float'])
    def test_init_invalid_sample_properties(self, lattice, invalid_sample_properties):
        # When Then Expect
        with pytest.raises(TypeError, match='sample_properties must be an instance of SampleProperties'):
            SampleModel(lattice=lattice, sample_properties=invalid_sample_properties)

    def test_unique_name_setter(self, lattice, sample_properties):
        # When
        sample_model = SampleModel(lattice=lattice, sample_properties=sample_properties)
        old_unique_name = sample_model.unique_name
        new_unique_name = global_object.generate_unique_name('renamed_sample_model')
        # Then
        sample_model.unique_name = new_unique_name
        # Expect
        assert sample_model.unique_name == new_unique_name
        assert global_object.registry[new_unique_name] is sample_model
        assert old_unique_name not in global_object.registry
        assert sample_model.display_name == new_unique_name
        assert sample_model.to_dict()['unique_name'] == new_unique_name

    def test_display_name_setter(self, lattice, sample_properties):
        # When
        sample_model = SampleModel(lattice=lattice, sample_properties=sample_properties)
        other = SampleModel(lattice=lattice, sample_properties=sample_properties)
        unique_name = sample_model.unique_name
        # Then
        sample_model.display_name = 'Pretty name'
        other.display_name = 'Pretty name'
        # Expect
        assert sample_model.display_name == 'Pretty name'
        assert other.display_name == 'Pretty name'
        assert sample_model.unique_name == unique_name

    def test_lattice_setter(self, sample_model):
        # When
        new_lattice = face_centered_cubic(length_a=3.6, atom=Atoms.Cu, debye_temperature=340.0)
        # Then
        sample_model.lattice = new_lattice
        # Expect
        assert sample_model.lattice is new_lattice

    def test_sample_properties_setter(self, sample_model):
        # When
        new_sample_properties = SampleProperties(sample_thickness=0.2, temperature=10.0)
        # Then
        sample_model.sample_properties = new_sample_properties
        # Expect
        assert sample_model.sample_properties is new_sample_properties

    @pytest.mark.parametrize(
        'attribute, invalid_value, message',
        [
            ('lattice', 'Fe', 'lattice must be an instance of Lattice'),
            ('lattice', None, 'lattice must be an instance of Lattice'),
            ('sample_properties', 1.0, 'sample_properties must be an instance of SampleProperties'),
            ('sample_properties', None, 'sample_properties must be an instance of SampleProperties'),
        ],
        ids=['lattice_string', 'lattice_none', 'sample_properties_float', 'sample_properties_none'],
    )
    def test_setter_invalid_leaves_value_unchanged(self, sample_model, attribute, invalid_value, message):
        # When
        original_value = getattr(sample_model, attribute)
        # Then Expect
        with pytest.raises(TypeError, match=message):
            setattr(sample_model, attribute, invalid_value)
        assert getattr(sample_model, attribute) is original_value

    def test_to_dict_from_dict_round_trip(self, lattice, sample_properties):
        # When
        sample_model = SampleModel(
            lattice=lattice, sample_properties=sample_properties, unique_name='my_sample', display_name='My sample'
        )
        dict_repr = sample_model.to_dict()
        global_object.registry.clear()
        # Then
        new_sample_model = SampleModel.from_dict(dict_repr)
        # Expect
        assert isinstance(new_sample_model, SampleModel)
        assert new_sample_model.unique_name == 'my_sample'
        assert new_sample_model.display_name == 'My sample'
        assert isinstance(new_sample_model.lattice, Lattice)
        assert new_sample_model.lattice.length_a.value == IRON_LENGTH_A
        assert new_sample_model.lattice.spacegroup == ('Im-3m', 229)
        assert isinstance(new_sample_model.sample_properties, SampleProperties)
        assert new_sample_model.sample_properties.sample_thickness.value == 1.0
        assert new_sample_model.sample_properties.temperature.value == 300.0

    # display

    def test_display(self, sample_model):
        # When Then
        view = sample_model.display()
        # Expect
        assert view._repr_html_().startswith('<iframe')
        assert view.page.count('"element": "Fe"') == 9  # 8 corner atoms and 1 body-centre atom

    def test_display_follows_lattice(self, sample_model):
        # When
        sample_model.lattice = face_centered_cubic(length_a=3.6, atom=Atoms.Cu, debye_temperature=340.0)
        # Then
        view = sample_model.display()
        # Expect
        assert view.page.count('"element": "Cu"') == 14  # 8 corner atoms and 6 face-centre atoms
        assert '"element": "Fe"' not in view.page

    def test_display_lattice_without_atom_sites_raises(self, sample_properties):
        # When
        sample_model = SampleModel(lattice=Lattice.cubic(length_a=3.0), sample_properties=sample_properties)
        # Then Expect
        with pytest.raises(LatticeError, match='at least one atom site'):
            sample_model.display()

    # spectrum

    def test_spectrum(self, sample_model):
        # When
        wavelengths = np.arange(1.0, 5.0, 0.1)
        # Then
        spectrum = sample_model.spectrum(wavelengths)
        # Expect
        assert isinstance(spectrum, sc.DataArray)
        assert spectrum.dims == ('t',)
        assert spectrum.unit == sc.units.dimensionless
        assert spectrum.coords['wavelength'].unit == sc.Unit('angstrom')
        assert np.array_equal(spectrum.coords['wavelength'].values, wavelengths)
        assert np.all((spectrum.values > 0.0) & (spectrum.values < 1.0))

    @pytest.mark.parametrize(
        'wavelengths',
        [
            [1.0, 2.0, 3.0, 4.0],
            (1.0, 2.0, 3.0, 4.0),
            [1, 2, 3, 4],
            np.array([1, 2, 3, 4], dtype=np.int32),
            np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
            sc.array(dims=['wavelength'], values=[1, 2, 3, 4], unit='angstrom'),
            sc.array(dims=['wavelength'], values=[0.1, 0.2, 0.3, 0.4], unit='nm'),
        ],
        ids=['list', 'tuple', 'int_list', 'int_ndarray', 'float32_ndarray', 'scipp_array_angstrom', 'scipp_array_nm'],
    )
    def test_spectrum_wavelength_input_types(self, sample_model, wavelengths):
        # When
        reference = sample_model.spectrum(np.array([1.0, 2.0, 3.0, 4.0]))
        # Then
        spectrum = sample_model.spectrum(wavelengths)
        # Expect
        assert spectrum.coords['wavelength'].unit == sc.Unit('angstrom')
        assert np.allclose(spectrum.coords['wavelength'].values, [1.0, 2.0, 3.0, 4.0])
        assert np.allclose(spectrum.values, reference.values)

    @pytest.mark.parametrize(
        'wavelength',
        [
            2.0,
            2,
            np.float64(2.0),
            np.float32(2.0),
            np.int64(2),
            [2.0],
            (2,),
            np.array([2], dtype=np.int32),
            np.array(2.0),
            sc.scalar(2.0, unit='angstrom'),
            sc.scalar(0.2, unit='nm'),
        ],
        ids=[
            'float',
            'int',
            'float64',
            'float32',
            'int64',
            'list',
            'tuple',
            'int_ndarray',
            '0d_ndarray',
            'scalar_variable_angstrom',
            'scalar_variable_nm',
        ],
    )
    def test_spectrum_single_wavelength(self, sample_model, wavelength):
        # When
        reference = sample_model.spectrum(np.array([1.0, 2.0, 3.0]))
        # Then
        spectrum = sample_model.spectrum(wavelength)
        # Expect
        assert spectrum.dims == ('t',)
        assert spectrum.shape == (1,)
        assert spectrum.coords['wavelength'].unit == sc.Unit('angstrom')
        assert np.allclose(spectrum.coords['wavelength'].values, [2.0])
        assert np.allclose(spectrum.values, reference.values[1])

    @pytest.mark.parametrize(
        'wavelengths',
        [
            sc.array(dims=['wavelength'], values=[1.0, 2.0]),
            sc.array(dims=['wavelength'], values=[1.0, 2.0], unit='s'),
        ],
        ids=['no_unit', 'wrong_unit'],
    )
    def test_spectrum_invalid_scipp_variable(self, sample_model, wavelengths):
        # When Then Expect
        with pytest.raises(UnitError, match='"wavelengths" must have units of length'):
            sample_model.spectrum(wavelengths)

    @pytest.mark.parametrize(
        'wavelengths',
        ['2', None, {1.0, 2.0}, 2.0 + 1j, False, np.True_],
        ids=['str', 'none', 'set', 'complex', 'bool', 'numpy_bool'],
    )
    def test_spectrum_invalid_type_raises(self, sample_model, wavelengths):
        # When Then Expect
        with pytest.raises(
            TypeError, match='wavelengths must be a np.ndarray, a sc.Variable array, a Sequence of values, or a real number'
        ):
            sample_model.spectrum(wavelengths)

    @pytest.mark.parametrize(
        'wavelengths',
        [np.ones((2, 2)), [[1.0, 2.0], [3.0, 4.0]], sc.ones(dims=['x', 'y'], shape=[2, 2], unit='angstrom')],
        ids=['2d_ndarray', 'nested_list', '2d_variable'],
    )
    def test_spectrum_not_one_dimensional_raises(self, sample_model, wavelengths):
        # When Then Expect
        with pytest.raises(ValueError, match='wavelengths must be a one-dimensional array or a single value'):
            sample_model.spectrum(wavelengths)

    def test_spectrum_empty_array_raises(self, sample_model):
        # When Then Expect
        with pytest.raises(ValueError, match='wavelengths must not be empty'):
            sample_model.spectrum(np.array([]))

    @pytest.mark.parametrize(
        'wavelengths',
        [
            ['1.0', '2.0'],
            (None, None),
            np.array([1.0 + 1j, 2.0]),
            sc.array(dims=['wavelength'], values=[True, False], unit='angstrom'),
        ],
        ids=['strings_list', 'none_tuple', 'complex_numpy_array', 'bool_scipp_array'],
    )
    def test_spectrum_invalid_array_type(self, sample_model, wavelengths):
        # When Then Expect
        with pytest.raises(TypeError, match='wavelengths must be of a numeric type'):
            sample_model.spectrum(wavelengths)

    @pytest.mark.parametrize(
        'wavelengths',
        [[0.0, 1.0], [1.0, -2.0], np.array([2, 0]), [1e-4, 2e-4]],
        ids=['zero', 'negative', 'int_zero', 'below_min'],
    )
    def test_spectrum_non_positive_raises(self, sample_model, wavelengths):
        # When Then Expect
        with pytest.raises(ValueError, match='wavelengths must be greater than'):
            sample_model.spectrum(wavelengths)

    @pytest.mark.parametrize(
        'wavelengths',
        [
            [float('nan'), 1.0],
            [1.0, float('inf')],
            np.array([1.0, -np.inf]),
            sc.array(dims=['wavelength'], values=[1.0, np.nan], unit='angstrom'),
            sc.array(dims=['wavelength'], values=[np.inf, 0.1], unit='nm'),
        ],
        ids=['nan', 'inf', 'minus_inf', 'variable_nan', 'variable_inf'],
    )
    def test_spectrum_non_finite_raises(self, sample_model, wavelengths):
        # When Then Expect
        with pytest.raises(ValueError, match='wavelengths must not contain NaN or infinite values'):
            sample_model.spectrum(wavelengths)

    def test_spectrum_lattice_without_atom_sites_raises(self, sample_properties):
        # When
        sample_model = SampleModel(lattice=Lattice.cubic(length_a=3.0), sample_properties=sample_properties)
        # Then Expect
        with pytest.raises(LatticeError, match='at least one atom site'):
            sample_model.spectrum([1.0, 2.0])

    def test_spectrum_lattice_overlapping_atom_sites_raises(self, sample_properties):
        # When
        atom_sites = [
            AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=300.0),
            AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=300.0),
        ]
        lattice = Lattice.cubic(length_a=3.0, atom_sites=atom_sites)
        sample_model = SampleModel(lattice=lattice, sample_properties=sample_properties)
        # Then Expect
        with pytest.raises(LatticeError, match='Invalid lattice structure'):
            sample_model.spectrum([1.0, 2.0])

    def test_spectrum_invalid_lattice_angles_raises(self, sample_properties):
        # When
        atom_sites = [
            AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=300.0),
            AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.5, debye_temperature=300.0),
        ]
        lattice = Lattice(
            length_a=3.0, length_b=3.0, length_c=3.0, alpha=120.0, beta=120.0, gamma=140.0, atom_sites=atom_sites
        )
        sample_model = SampleModel(lattice=lattice, sample_properties=sample_properties)
        # Then Expect
        with pytest.raises(LatticeError, match='Invalid lattice structure'):
            sample_model.spectrum([1.0, 2.0])

    def test_spectrum_non_standardized_lattice_warns(self, non_standard_hcp_lattice, sample_properties):
        # When
        sample_model = SampleModel(lattice=non_standard_hcp_lattice, sample_properties=sample_properties)
        # Then
        with pytest.warns(LatticeWarning, match='(?s)internally.*do not match the standardized positions') as record:
            sample_model.spectrum([1.0, 2.0])
        # Expect
        assert len([warning for warning in record if issubclass(warning.category, LatticeWarning)]) == 1
        assert sample_model.lattice.atom_sites[0].fract_c.value == 0.0  # The lattice itself is not standardized

    @pytest.mark.parametrize(
        'lattice, offset',
        [
            (
                hexagonal_close_packed(length_a=3.209364512345678, length_c=5.21, atom=Atoms.Mg, debye_temperature=300.0),
                (0.2, 0.1, 0.3),
            ),
            (body_centered_cubic(length_a=IRON_LENGTH_A, atom=Atoms.Fe, debye_temperature=400.0), (0.0, 0.5, 0.0)),
            (
                Lattice(
                    length_a=5.65,
                    length_b=5.65,
                    length_c=5.65,
                    atom_sites=sorted(
                        zincblende(
                            length_a=5.65, atom1=Atoms.Ga, atom2=Atoms.As, debye_temperature1=300.0, debye_temperature2=250.0
                        ).atom_sites,
                        key=lambda site: site.atom.name != 'Ga',
                    ),
                ),
                (0.2, -0.1, -0.3),
            ),
        ],
        ids=[
            'valid_angles_from_rounded_lengths',
            'standard_positions_belong_to_wrong_atoms',
            'standardized_cell_orders_species_differently',
        ],
    )
    def test_spectrum_standardize_shifted_lattice(self, lattice, offset, sample_properties):
        # When
        wavelengths = np.linspace(1.0, 8.0, 81)
        sample_model = SampleModel(lattice=lattice, sample_properties=sample_properties)
        reference = sample_model.spectrum(wavelengths)
        for site in lattice.atom_sites:
            site.fract_a = site.fract_a.value + offset[0]
            site.fract_b = site.fract_b.value + offset[1]
            site.fract_c = site.fract_c.value + offset[2]
        # Then
        with pytest.warns(LatticeWarning, match='do not match the standardized positions'):
            internally_standardized = sample_model.spectrum(wavelengths)
        lattice.standardize_lattice()
        with warnings.catch_warnings():
            warnings.simplefilter('error', category=LatticeWarning)
            standardized = sample_model.spectrum(wavelengths)
        # Expect
        assert np.allclose(internally_standardized.values, reference.values)
        assert np.allclose(standardized.values, reference.values)

    def test_spectrum_standardize_primitive_cell(self, lattice, sample_properties):
        # When
        # The primitive cell holds 1 atom, while the standard cell holds 2
        primitive_length = IRON_LENGTH_A * np.sqrt(3) / 2
        primitive_angle = np.degrees(np.arccos(-1 / 3))
        site = AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=400.0)
        primitive_lattice = Lattice(
            length_a=primitive_length,
            length_b=primitive_length,
            length_c=primitive_length,
            alpha=primitive_angle,
            beta=primitive_angle,
            gamma=primitive_angle,
            atom_sites=[site],
        )
        sample_model = SampleModel(lattice=primitive_lattice, sample_properties=sample_properties)
        wavelengths = np.linspace(1.0, 8.0, 81)
        reference = SampleModel(lattice=lattice, sample_properties=sample_properties).spectrum(wavelengths)
        # Then
        with pytest.warns(LatticeWarning, match='different number of atoms than the standard unit cell'):
            internally_standardized = sample_model.spectrum(wavelengths)
        primitive_lattice.standardize_lattice()
        with warnings.catch_warnings():
            warnings.simplefilter('error', category=LatticeWarning)
            standardized = sample_model.spectrum(wavelengths)
        # Expect
        assert np.allclose(internally_standardized.values, reference.values)
        assert np.allclose(standardized.values, reference.values)

    def test_spectrum_standardize_inexact_angle(self, lattice, sample_properties):
        # When
        sites = [
            AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=400.0),
            AtomSite(atom=Atoms.Fe, fract_a=0.5, fract_b=0.5, fract_c=0.5, debye_temperature=400.0),
        ]
        inexact_lattice = Lattice(
            length_a=IRON_LENGTH_A, length_b=IRON_LENGTH_A, length_c=IRON_LENGTH_A, gamma=90.004, atom_sites=sites
        )
        with pytest.warns(LatticeWarning, match='The lattice vectors do not match the standardized lattice vectors'):
            assert inexact_lattice.spacegroup == ('Im-3m', 229)  # The lattice is still BCC iron
        wavelengths = np.linspace(1.0, 8.0, 81)
        sample_model = SampleModel(lattice=inexact_lattice, sample_properties=sample_properties)
        reference = SampleModel(lattice=lattice, sample_properties=sample_properties).spectrum(wavelengths)
        # Then
        with pytest.warns(LatticeWarning, match='The lattice vectors do not match the standardized lattice vectors'):
            internally_standardized = sample_model.spectrum(wavelengths)
        inexact_lattice.standardize_lattice()
        with warnings.catch_warnings():
            warnings.simplefilter('error', category=LatticeWarning)
            standardized = sample_model.spectrum(wavelengths)
        # Expect
        assert np.allclose(internally_standardized.values, reference.values)
        assert np.allclose(standardized.values, reference.values)

    def test_spectrum_standardize_inexact_length(self, sample_properties):
        # When
        exact_lattice = hexagonal_close_packed(length_a=3.21, length_c=5.21, atom=Atoms.Mg, debye_temperature=300.0)
        sites = [
            AtomSite(atom=Atoms.Mg, fract_a=1 / 3, fract_b=2 / 3, fract_c=0.25, debye_temperature=300.0),
            AtomSite(atom=Atoms.Mg, fract_a=2 / 3, fract_b=1 / 3, fract_c=0.75, debye_temperature=300.0),
        ]
        inexact_lattice = Lattice(length_a=3.21, length_b=3.21 * (1 + 1e-6), length_c=5.21, gamma=120.0, atom_sites=sites)
        with pytest.warns(LatticeWarning, match='The lattice vectors do not match the standardized lattice vectors'):
            assert inexact_lattice.spacegroup == ('P6_3/mmc', 194)  # The lattice is still HCP
        wavelengths = np.linspace(1.0, 8.0, 81)
        sample_model = SampleModel(lattice=inexact_lattice, sample_properties=sample_properties)
        reference = SampleModel(lattice=exact_lattice, sample_properties=sample_properties).spectrum(wavelengths)
        # Then
        with pytest.warns(LatticeWarning, match='The lattice vectors do not match the standardized lattice vectors'):
            internally_standardized = sample_model.spectrum(wavelengths)
        inexact_lattice.standardize_lattice()
        with warnings.catch_warnings():
            warnings.simplefilter('error', category=LatticeWarning)
            standardized = sample_model.spectrum(wavelengths)
        # Expect
        assert np.allclose(internally_standardized.values, reference.values)
        assert np.allclose(standardized.values, reference.values)

    # plot

    def test_plot_defaults(self, sample_model, plot_setup):
        # When
        expected_max = sample_model.spectrum(np.linspace(0.5, 8, 401)).max().value
        # Then
        fig = sample_model.plot()
        # Expect
        assert fig.canvas.title == sample_model.unique_name + ' - Transmission spectrum'
        assert fig.canvas.xlabel == 'Wavelength [Å]'
        assert fig.canvas.ylabel == 'Transmission'
        assert fig.canvas.ymin == 0.0
        assert fig.canvas.ymax == pytest.approx(1.1 * expected_max)
        line = fig.canvas.ax.get_lines()[0]
        assert len(line.get_xdata()) == 401
        assert line.get_xdata()[0] == pytest.approx(0.5)
        assert line.get_xdata()[-1] == pytest.approx(8.0)

    def test_plot_ymax_nearly_transparent_sample(self, lattice, plot_setup):
        # When
        thin_sample = SampleModel(lattice=lattice, sample_properties=SampleProperties(sample_thickness=1e-3, temperature=300))
        # Then
        fig = thin_sample.plot()
        # Expect
        assert 1.09 < fig.canvas.ymax <= 1.1

    def test_plot_custom_wavelengths(self, sample_model, plot_setup):
        # When
        wavelengths = sc.linspace('wavelength', 0.1, 0.5, 21, unit='nm')
        # Then
        fig = sample_model.plot(wavelengths)
        # Expect
        line_x = fig.canvas.ax.get_lines()[0].get_xdata()
        assert len(line_x) == 21
        assert line_x[0] == pytest.approx(1.0)
        assert line_x[-1] == pytest.approx(5.0)
        assert fig.canvas.xlabel == 'Wavelength [Å]'

    def test_plot_user_overwrite(self, sample_model, plot_setup):
        # When Then
        fig = sample_model.plot(title='Custom title', ylabel='T', ymax=2.0)
        # Expect
        assert fig.canvas.title == 'Custom title'
        assert fig.canvas.ylabel == 'T'
        assert fig.canvas.ymax == 2.0
        assert fig.canvas.xlabel == 'Wavelength [Å]'

    def test_plot_invalid_wavelengths_raises(self, sample_model, plot_setup):
        # When Then Expect
        with pytest.raises(ValueError, match='wavelengths must be greater than'):
            sample_model.plot([-1.0, 1.0])
