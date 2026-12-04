# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import numbers
from typing import TYPE_CHECKING
from typing import Any

from easyscience import Parameter
from easyscience import global_object
from easyscience.base_classes import ModelBase

if TYPE_CHECKING:
    from easyscience.variable import DescriptorBase

TEMPERATURE_INFINITESIMAL = 1e-9
THICKNESS_INFINITESIMAL = 1e-5


class SampleProperties(ModelBase):
    """
    A [`SampleProperties`][.] object represents the macroscopic, and other non-[`Lattice`][...lattice.Lattice],
    physical properties of a sample to be modelled.

    Together with a [`Lattice`][...lattice.Lattice] object, which describes the
    _atomic_ structure of the sample, this object **defines** the model of the sample.

    Example
    -------
    Creating a [`SampleProperties`][.] object:
    ```python
    from easyimaging.sample_model import SampleProperties

    sample_props = SampleProperties(
        sample_thickness=0.1,
        temperature=300.0,
    )
    ```
    """

    def __init__(
        self,
        sample_thickness: numbers.Real,
        temperature: numbers.Real | None = None,
        unique_name: str | None = None,
        display_name: str | None = None,
    ):
        """
        Initialize a SampleProperties object.

        Parameters
        ----------
        sample_thickness : int | float
            The thickness of the sample in cm.
        temperature : int | float | None
            The temperature of the sample in Kelvin. If not provided, defaults to 300 K.
        unique_name : str | None
            A unique identifier for the [`SampleProperties`][..]. Defaults to ``'SampleProperties'`` appended by a unique
            integer.
        display_name : str | None
            A prettily formatted name for the [`SampleProperties`][..]. Defaults to [`unique_name`][..unique_name] if not
            provided.

        Raises
        ------
        TypeError
            If `sample_thickness` or `temperature` is not a numeric value.
        ValueError
            If `sample_thickness` or `temperature` is not positive and finite.
        """
        if temperature is not None:
            self._validate_temperature(temperature)
        self._validate_thickness(sample_thickness)
        super().__init__(unique_name=unique_name, display_name=display_name)
        if temperature is None:
            global_object.log.warning(
                f"Temperature not provided for SampleProperties '{self.unique_name}'. Setting to default value of 300 K."
            )
            temperature = 300.0
        self._temperature = Parameter(
            value=temperature,
            unit='K',
            min=TEMPERATURE_INFINITESIMAL,
            fixed=True,
            unique_name=global_object.generate_unique_name(f'{self.unique_name}_temperature'),
        )
        self._temperature._default_unique_name = True
        self._sample_thickness = Parameter(
            value=sample_thickness,
            unit='cm',
            min=THICKNESS_INFINITESIMAL,
            fixed=True,
            unique_name=global_object.generate_unique_name(f'{self.unique_name}_sample_thickness'),
        )
        self._sample_thickness._default_unique_name = True

    @property
    def temperature(self) -> Parameter:
        """The physical temperature of the sample.

        Parameters
        ----------
        value : int | float
            A positive number. The unit is assumed to be Kelvin.

        Returns
        -------
        Parameter
            The [`Parameter`][easyscience.variable.Parameter] holding the temperature of the sample.

        Raises
        ------
        TypeError
            If ``value`` is not a number.
        ValueError
            If ``value`` is not positive and finite.
        """
        return self._temperature

    @temperature.setter
    def temperature(self, value: numbers.Real):
        self._validate_temperature(value)
        self._temperature.value = value

    @property
    def sample_thickness(self) -> Parameter:
        """The thickness of the sample in the optical axis / neutron-ray path.

        Parameters
        ----------
        value : int | float
            A positive number. The unit is assumed to be centimeters.

        Returns
        -------
        Parameter
            The [`Parameter`][easyscience.variable.Parameter] holding the thickness of the sample.

        Raises
        ------
        TypeError
            If ``value`` is not a number.
        ValueError
            If ``value`` is not positive and finite.
        """
        return self._sample_thickness

    @sample_thickness.setter
    def sample_thickness(self, value: numbers.Real):
        self._validate_thickness(value)
        self._sample_thickness.value = value

    @property
    def unique_name(self) -> str:
        """
        The unique identifier of the SampleProperties object.

        Parameters
        ----------
        value : str
            The new unique name for the [SampleProperties][..] object.

        Returns
        -------
        str
            The current unique name of the [SampleProperties][..].

        Raises
        ------
        TypeError
            If ``value`` is not a string.
        ValueError
            If the new unique name is already in use.

        Notes
        -----
        Setting a new unique name does not free up the old name.
        """
        return super().unique_name

    @unique_name.setter
    # Setters have no docstrings. They should be written in the getter docstring instead.
    def unique_name(self, value: str):
        super(SampleProperties, type(self)).unique_name.fset(self, value)

    @property
    def display_name(self) -> str:
        """
        The pretty display name of the SampleProperties object.

        This name is used when the object is displayed in user interfaces and reports.

        Parameters
        ----------
        value : str | None
            The new display name for the [SampleProperties][..] object.

        Returns
        -------
        str
            The current display name of the [SampleProperties][..].

        Raises
        ------
        TypeError
            If ``value`` is not a string or ``None``.

        Notes
        -----
        If it has not been set, the [unique name][..unique_name] of the [SampleProperties][..] object
        will be used as its display name.
        """
        return super().display_name

    @display_name.setter
    # Setters have no docstrings. They should be written in the getter docstring instead.
    def display_name(self, value: str):
        super(SampleProperties, type(self)).display_name.fset(self, value)

    def _validate_temperature(self, value: numbers.Real):
        if not isinstance(value, numbers.Real) or isinstance(value, bool):
            raise TypeError('"temperature" must be a numeric value')
        if value <= TEMPERATURE_INFINITESIMAL or not math.isfinite(value):
            raise ValueError('"temperature" must be positive and finite')

    def _validate_thickness(self, value: numbers.Real):
        if not isinstance(value, numbers.Real) or isinstance(value, bool):
            raise TypeError('"sample_thickness" must be a numeric value')
        if value <= THICKNESS_INFINITESIMAL or not math.isfinite(value):
            raise ValueError('"sample_thickness" must be positive and finite')

    def get_all_variables(self) -> list[DescriptorBase]:
        """
        Get all ``Descriptors`` and ``Parameters`` in the sample properties object.


        Notes
        -----
        Fittable [`Parameters`][easyscience.Parameter] is a subset of
        [`Descriptors`][easyscience.variable.descriptor_base.DescriptorBase] and are hence also included in the list.


        Returns
        -------
        list[DescriptorBase]
            A list of all [`Descriptors`][easyscience.variable.descriptor_base.DescriptorBase] contained in the
            [`SampleProperties`][..] object.
        """
        return super().get_all_variables()

    def get_all_parameters(self) -> list[Parameter]:
        """
        Get **all** ``Parameters`` in the sample properties object.

        Returns
        -------
        list[Parameter]
            A list of all [`Parameters`][easyscience.Parameter] contained in the [`SampleProperties`][..] object.
        """
        return super().get_all_parameters()

    def get_fittable_parameters(self) -> list[Parameter]:
        """
        Get all **fittable** ``Parameters`` in the sample properties object.

        In comparison to [`get_all_parameters`][..get_all_parameters], this method excludes _dependent_
        [`Parameters`][easyscience.Parameter].

        Returns
        -------
        list[Parameter]
            A list of all fittable [`Parameters`][easyscience.Parameter] contained in the [`SampleProperties`][..] object.
        """
        return super().get_fittable_parameters()

    def get_free_parameters(self) -> list[Parameter]:
        """
        Get all **free** ``Parameters`` in the sample properties object.

        In comparison to [`get_fittable_parameters`][..get_fittable_parameters], this method also excludes currently _fixed_
        [`Parameters`][easyscience.Parameter].

        Returns
        -------
        list[Parameter]
            A list of all free [`Parameters`][easyscience.Parameter] contained in the [`SampleProperties`][..] object.
        """
        return super().get_free_parameters()

    def to_dict(self, skip: list[str] | None = None) -> dict[str, Any]:
        """Convert the SampleProperties object to a dictionary representation.

        Used for saving the [SampleProperties][..] to file.

        Parameters
        ----------
        skip : list[str] | None
            A list of attribute names to exclude from the output dictionary.

        Returns
        -------
        dict[str, Any]
            A dictionary representation of the [SampleProperties][..] object.

        Notes
        -----
        A [unique_name][..unique_name] that was generated automatically is not
        written to the dictionary; only an explicitly supplied one is, so that a
        deserialized object gets a fresh name instead of clashing with an existing one.
        Likewise [display_name][..display_name] is omitted when it has not been set.
        """
        return super().to_dict(skip=skip)

    @classmethod
    def from_dict(cls, obj_dict: dict[str, Any]) -> SampleProperties:
        """Recreate the SampleProperties object from its dictionary representation created with the [to_dict][to_dict] method.

        Parameters
        ----------
        obj_dict : dict
            A dictionary representation of the [SampleProperties][..] object.

        Returns
        -------
        SampleProperties
            An instance of the [SampleProperties][..] object recreated from the dictionary.

        Raises
        ------
        ValueError
            If the dictionary does not represent a serialized [SampleProperties][..] object.
        """
        return super().from_dict(obj_dict)

    def __copy__(self) -> SampleProperties:
        """Create a deep copy of the SampleProperties object.

        Notes
        -----
        This uses the [to_dict][to_dict] and [from_dict][from_dict] methods to create the deep copy.

        Returns
        -------
        SampleProperties
            A deep copy of the SampleProperties object.
        """
        return super().__copy__()

    def __repr__(self):
        """Return a string representation of the SampleProperties object.

        Returns
        -------
        str
            A human-readable summary including the unique name and display name.
        """
        return (
            f"SampleProperties: '{self.display_name}' with temperature={self.temperature.value} and "
            f'sample_thickness={self.sample_thickness.value}'
        )
