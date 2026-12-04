# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import logging

import numpy as np
import pytest
from easyscience import global_object

from easyimaging.sample_model import SampleProperties
from easyimaging.sample_model.sample_properties import TEMPERATURE_INFINITESIMAL
from easyimaging.sample_model.sample_properties import THICKNESS_INFINITESIMAL


class TestSampleProperties:
    @pytest.fixture
    def sample_properties(self):
        return SampleProperties(
            sample_thickness=0.5,
            temperature=77.0,
            unique_name=global_object.generate_unique_name('test_sample_properties'),
            display_name='Test Sample Properties',
        )

    def test_init_valid(self, sample_properties):
        # When Then
        properties = sample_properties
        # Expect
        assert properties.sample_thickness.value == 0.5
        assert properties.sample_thickness.unit == 'cm'
        assert properties.sample_thickness.min == THICKNESS_INFINITESIMAL
        assert properties.sample_thickness.max == np.inf
        assert properties.sample_thickness.fixed
        assert properties.temperature.value == 77.0
        assert properties.temperature.unit == 'K'
        assert properties.temperature.min == TEMPERATURE_INFINITESIMAL
        assert properties.temperature.max == np.inf
        assert properties.temperature.fixed
        assert properties.unique_name.startswith('test_sample_properties')
        assert properties.display_name == 'Test Sample Properties'

    def test_init_defaults(self, caplog):
        # When
        with caplog.at_level(logging.WARNING):
            properties = SampleProperties(sample_thickness=1.0)
        # Then
        unique_name = properties.unique_name
        # Expect
        assert properties.temperature.value == 300.0
        assert any('Temperature not provided' in record.message for record in caplog.records)
        assert unique_name.startswith('SampleProperties')
        assert properties.display_name == unique_name
        assert properties.temperature.unique_name.startswith(unique_name + '_temperature')
        assert properties.sample_thickness.unique_name.startswith(unique_name + '_sample_thickness')

    def test_init_with_temperature_does_not_warn(self, caplog):
        # When
        with caplog.at_level(logging.WARNING):
            SampleProperties(sample_thickness=1.0, temperature=300.0)
        # Then Expect
        assert not any('Temperature not provided' in record.message for record in caplog.records)

    def test_init_numpy_types(self):
        # When
        properties = SampleProperties(sample_thickness=np.float32(0.5), temperature=np.int64(10))
        # Then Expect
        assert properties.sample_thickness.value == 0.5
        assert properties.temperature.value == 10.0

    @pytest.mark.parametrize(
        'invalid_value, error, message',
        [
            (0.0, ValueError, '"sample_thickness" must be positive'),
            (-1.0, ValueError, '"sample_thickness" must be positive'),
            (float('nan'), ValueError, '"sample_thickness" must be positive and finite'),
            (float('inf'), ValueError, '"sample_thickness" must be positive and finite'),
            (float('-inf'), ValueError, '"sample_thickness" must be positive and finite'),
            ('1.0', TypeError, '"sample_thickness" must be a numeric value'),
            (None, TypeError, '"sample_thickness" must be a numeric value'),
            (True, TypeError, '"sample_thickness" must be a numeric value'),
        ],
        ids=['zero', 'negative', 'nan', 'inf', 'minus_inf', 'string', 'none', 'bool'],
    )
    def test_init_invalid_sample_thickness(self, invalid_value, error, message):
        # When Then Expect
        with pytest.raises(error, match=message):
            SampleProperties(sample_thickness=invalid_value, temperature=300.0)

    @pytest.mark.parametrize(
        'invalid_value, error, message',
        [
            (0.0, ValueError, '"temperature" must be positive'),
            (-10.0, ValueError, '"temperature" must be positive'),
            (float('nan'), ValueError, '"temperature" must be positive and finite'),
            (float('inf'), ValueError, '"temperature" must be positive and finite'),
            (float('-inf'), ValueError, '"temperature" must be positive and finite'),
            ('300', TypeError, '"temperature" must be a numeric value'),
            (False, TypeError, '"temperature" must be a numeric value'),
        ],
        ids=['zero', 'negative', 'nan', 'inf', 'minus_inf', 'string', 'bool'],
    )
    def test_init_invalid_temperature(self, invalid_value, error, message):
        # When Then Expect
        with pytest.raises(error, match=message):
            SampleProperties(sample_thickness=1.0, temperature=invalid_value)

    def test_unique_name_setter(self):
        # When
        properties = SampleProperties(sample_thickness=1.0, temperature=300.0)
        old_unique_name = properties.unique_name
        new_unique_name = global_object.generate_unique_name('renamed_properties')
        # Then
        properties.unique_name = new_unique_name
        # Expect
        assert properties.unique_name == new_unique_name
        assert global_object.registry[new_unique_name] is properties
        assert old_unique_name not in global_object.registry
        assert properties.display_name == new_unique_name
        assert properties.to_dict()['unique_name'] == new_unique_name

    def test_display_name_setter(self):
        # When
        properties = SampleProperties(sample_thickness=1.0, temperature=300.0)
        other = SampleProperties(sample_thickness=1.0, temperature=300.0)
        unique_name = properties.unique_name
        # Then
        properties.display_name = 'Pretty name'
        other.display_name = 'Pretty name'
        # Expect
        assert properties.display_name == 'Pretty name'
        assert other.display_name == 'Pretty name'
        assert properties.unique_name == unique_name

    @pytest.mark.parametrize('value', [2.0, np.float32(2.0), np.int64(2)], ids=['float', 'float32', 'int64'])
    def test_sample_thickness_setter(self, sample_properties, value):
        # When
        properties = sample_properties
        parameter = properties.sample_thickness
        # Then
        properties.sample_thickness = value
        # Expect
        assert properties.sample_thickness is parameter  # The Parameter is updated, not replaced
        assert properties.sample_thickness.value == 2.0

    @pytest.mark.parametrize('value', [150.0, np.float32(150.0), np.int64(150)], ids=['float', 'float32', 'int64'])
    def test_temperature_setter(self, sample_properties, value):
        # When
        properties = sample_properties
        parameter = properties.temperature
        # Then
        properties.temperature = value
        # Expect
        assert properties.temperature is parameter  # The Parameter is updated, not replaced
        assert properties.temperature.value == 150.0

    @pytest.mark.parametrize(
        'invalid_value, error',
        [
            (0.0, ValueError),
            (-1.0, ValueError),
            (float('nan'), ValueError),
            (float('inf'), ValueError),
            ('thick', TypeError),
            (np.False_, TypeError),
            (True, TypeError),
            (None, TypeError),
        ],
        ids=[
            'zero',
            'negative',
            'nan',
            'inf',
            'string',
            'numpy_bool',
            'bool',
            'none',
        ],
    )
    @pytest.mark.parametrize('attribute', ['sample_thickness', 'temperature'])
    def test_setter_invalid_leaves_value_unchanged(self, sample_properties, attribute, invalid_value, error):
        # When
        properties = sample_properties
        original_value = getattr(properties, attribute).value
        # Then Expect
        with pytest.raises(error, match=f'"{attribute}" must be'):
            setattr(properties, attribute, invalid_value)
        assert getattr(properties, attribute).value == original_value

    def test_parameters_are_not_fitted_by_default(self, sample_properties):
        # When
        properties = sample_properties
        # Then
        all_parameters = properties.get_all_parameters()
        # Expect
        assert sorted(map(id, all_parameters)) == sorted(map(id, [properties.sample_thickness, properties.temperature]))
        assert properties.get_free_parameters() == []

    def test_to_dict_from_dict_round_trip(self, sample_properties):
        # When
        sample_properties.sample_thickness.convert_unit('mm')
        sample_properties.temperature.min = 50.0
        dict_repr = sample_properties.to_dict()
        global_object.registry.clear()
        # Then
        new_properties = SampleProperties.from_dict(dict_repr)
        # Expect
        assert isinstance(new_properties, SampleProperties)
        assert new_properties.unique_name == sample_properties.unique_name
        assert new_properties.display_name == 'Test Sample Properties'
        assert new_properties.sample_thickness.value == 5.0
        assert new_properties.sample_thickness.unit == 'mm'
        assert new_properties.temperature.value == 77.0
        assert new_properties.temperature.unit == 'K'
        assert new_properties.temperature.min == 50.0

    def test_to_dict_from_dict_default_unique_name_does_not_require_clear_registry(self):
        # When
        properties = SampleProperties(sample_thickness=0.5, temperature=170.0)
        dict_repr = properties.to_dict()
        assert properties.sample_thickness.unique_name.startswith(f'{properties.unique_name}_sample_thickness_')
        assert properties.temperature.unique_name.startswith(f'{properties.unique_name}_temperature_')
        # Then Expect
        new_properties = SampleProperties.from_dict(dict_repr)
        assert new_properties.unique_name != properties.unique_name
        assert new_properties.unique_name.startswith('SampleProperties_')
        assert new_properties.sample_thickness.value == 0.5
        assert new_properties.sample_thickness.unit == 'cm'
        assert new_properties.temperature.value == 170.0
        assert new_properties.temperature.unit == 'K'
