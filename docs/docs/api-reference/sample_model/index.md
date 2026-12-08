---
icon: material/puzzle
---

# :fontawesome-solid-puzzle-piece: Sample Model

This module contains all the objects which makes up the model of the
physical sample.

- [SampleModel](sample_model.md) - The main model class used to interface
  `EasyImaging` to backend calculators, such as `NCrystal`, to do the
  actual model calculations.
- [Lattice](lattice.md) - The crystallographic unit cell of the sample
  model.
- [AtomSite](atom_site.md) - The atomic sites of a crystallographic
  lattice.
- [Atoms](atoms.md) - The atomic species occupying an atomic site.
- [crystals](crystals.md) - A module containing convenience functions to
  easily create and occupy common crystallographic lattices.
- [SampleProperties](sample_properties.md) - The physical properties of
  the sample which are not part of a crystallographic `Lattice`.
