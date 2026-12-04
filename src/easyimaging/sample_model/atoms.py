# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class Atom:
    """A dataclass representing a known atomic species, identified by its element symbol and an optional isotope
    mass number.

    This is the base class of the [`Atoms`][..Atoms] enumeration, where each member is an [`Atom`][.] instance.

    Attributes
    ----------
    element : str
        The chemical element symbol, e.g. ``'Mg'``.
    isotope : int | None
        The isotope mass number, e.g. ``56`` for iron-56. ``None`` indicates the naturally occurring
        (isotopically unspecified) abundance of the element.
    enum_id : int
        A unique numeric identifier for the atomic species.
    """

    element: str
    isotope: int | None
    enum_id: int


class Atoms(Atom, Enum):
    """An enumeration of known atomic species, each member being an [`Atom`][..Atom] instance with its ``element``,
    ``isotope``, and ``enum_id`` attributes.

    Members are named after their element symbol for the naturally occurring abundance, e.g. ``Atoms.Fe``, and
    after their element symbol followed by the isotope mass number for a specific isotope, e.g. ``Atoms.Fe56``.

    Example
    -------
    ```python
    from easyimaging.sample_model import Atoms

    natural_iron = Atoms.Fe
    iron_56 = Atoms.Fe56
    iron_56_by_name = Atoms['Fe56']

    print(natural_iron.element, natural_iron.isotope)  # 'Fe' None
    print(iron_56.element, iron_56.isotope)  # 'Fe' 56
    print(iron_56 in Atoms)  # True
    ```
    """

    H = 'H', None, 11
    H1 = 'H', 1, 12
    H2 = 'H', 2, 13
    H3 = 'H', 3, 14
    He = 'He', None, 21
    He3 = 'He', 3, 22
    He4 = 'He', 4, 23
    Li = 'Li', None, 31
    Li6 = 'Li', 6, 32
    Li7 = 'Li', 7, 33
    Be = 'Be', None, 41
    Be9 = 'Be', 9, 42
    B = 'B', None, 51
    B10 = 'B', 10, 52
    B11 = 'B', 11, 53
    C = 'C', None, 61
    C12 = 'C', 12, 62
    C13 = 'C', 13, 63
    N = 'N', None, 71
    N14 = 'N', 14, 72
    N15 = 'N', 15, 73
    O = 'O', None, 81  # noqa: E741
    O16 = 'O', 16, 82
    O17 = 'O', 17, 83
    O18 = 'O', 18, 84
    F = 'F', None, 91
    F19 = 'F', 19, 92
    Ne = 'Ne', None, 101
    Ne20 = 'Ne', 20, 102
    Ne21 = 'Ne', 21, 103
    Ne22 = 'Ne', 22, 104
    Na = 'Na', None, 111
    Na23 = 'Na', 23, 112
    Mg = 'Mg', None, 121
    Mg24 = 'Mg', 24, 122
    Mg25 = 'Mg', 25, 123
    Mg26 = 'Mg', 26, 124
    Al = 'Al', None, 131
    Al27 = 'Al', 27, 132
    Si = 'Si', None, 141
    Si28 = 'Si', 28, 142
    Si29 = 'Si', 29, 143
    Si30 = 'Si', 30, 144
    P = 'P', None, 151
    P31 = 'P', 31, 152
    S = 'S', None, 161
    S32 = 'S', 32, 162
    S33 = 'S', 33, 163
    S34 = 'S', 34, 164
    S36 = 'S', 36, 165
    Cl = 'Cl', None, 171
    Cl35 = 'Cl', 35, 172
    Cl37 = 'Cl', 37, 173
    Ar = 'Ar', None, 181
    Ar36 = 'Ar', 36, 182
    Ar38 = 'Ar', 38, 183
    Ar40 = 'Ar', 40, 184
    K = 'K', None, 191
    K39 = 'K', 39, 192
    K40 = 'K', 40, 193
    K41 = 'K', 41, 194
    Ca = 'Ca', None, 201
    Ca40 = 'Ca', 40, 202
    Ca42 = 'Ca', 42, 203
    Ca43 = 'Ca', 43, 204
    Ca44 = 'Ca', 44, 205
    Ca46 = 'Ca', 46, 206
    Ca48 = 'Ca', 48, 207
    Sc = 'Sc', None, 211
    Sc45 = 'Sc', 45, 212
    Ti = 'Ti', None, 221
    Ti46 = 'Ti', 46, 222
    Ti47 = 'Ti', 47, 223
    Ti48 = 'Ti', 48, 224
    Ti49 = 'Ti', 49, 225
    Ti50 = 'Ti', 50, 226
    V = 'V', None, 231
    V50 = 'V', 50, 232
    V51 = 'V', 51, 233
    Cr = 'Cr', None, 241
    Cr50 = 'Cr', 50, 242
    Cr52 = 'Cr', 52, 243
    Cr53 = 'Cr', 53, 244
    Cr54 = 'Cr', 54, 245
    Mn = 'Mn', None, 251
    Mn55 = 'Mn', 55, 252
    Fe = 'Fe', None, 261
    Fe54 = 'Fe', 54, 262
    Fe56 = 'Fe', 56, 263
    Fe57 = 'Fe', 57, 264
    Fe58 = 'Fe', 58, 265
    Co = 'Co', None, 271
    Co59 = 'Co', 59, 272
    Ni = 'Ni', None, 281
    Ni58 = 'Ni', 58, 282
    Ni60 = 'Ni', 60, 283
    Ni61 = 'Ni', 61, 284
    Ni62 = 'Ni', 62, 285
    Ni64 = 'Ni', 64, 286
    Cu = 'Cu', None, 291
    Cu63 = 'Cu', 63, 292
    Cu65 = 'Cu', 65, 293
    Zn = 'Zn', None, 301
    Zn64 = 'Zn', 64, 302
    Zn66 = 'Zn', 66, 303
    Zn67 = 'Zn', 67, 304
    Zn68 = 'Zn', 68, 305
    Zn70 = 'Zn', 70, 306
    Ga = 'Ga', None, 311
    Ga69 = 'Ga', 69, 312
    Ga71 = 'Ga', 71, 313
    Ge = 'Ge', None, 321
    Ge70 = 'Ge', 70, 322
    Ge72 = 'Ge', 72, 323
    Ge73 = 'Ge', 73, 324
    Ge74 = 'Ge', 74, 325
    Ge76 = 'Ge', 76, 326
    As = 'As', None, 331
    As75 = 'As', 75, 332
    Se = 'Se', None, 341
    Se74 = 'Se', 74, 342
    Se76 = 'Se', 76, 343
    Se77 = 'Se', 77, 344
    Se78 = 'Se', 78, 345
    Se80 = 'Se', 80, 346
    Se82 = 'Se', 82, 347
    Br = 'Br', None, 351
    Br79 = 'Br', 79, 352
    Br81 = 'Br', 81, 353
    Kr = 'Kr', None, 361
    Kr86 = 'Kr', 86, 362
    Rb = 'Rb', None, 371
    Rb85 = 'Rb', 85, 372
    Rb87 = 'Rb', 87, 373
    Sr = 'Sr', None, 381
    Sr84 = 'Sr', 84, 382
    Sr86 = 'Sr', 86, 383
    Sr87 = 'Sr', 87, 384
    Sr88 = 'Sr', 88, 385
    Y = 'Y', None, 391
    Y89 = 'Y', 89, 392
    Zr = 'Zr', None, 401
    Zr90 = 'Zr', 90, 402
    Zr91 = 'Zr', 91, 403
    Zr92 = 'Zr', 92, 404
    Zr94 = 'Zr', 94, 405
    Zr96 = 'Zr', 96, 406
    Nb = 'Nb', None, 411
    Nb93 = 'Nb', 93, 412
    Mo = 'Mo', None, 421
    Mo92 = 'Mo', 92, 422
    Mo94 = 'Mo', 94, 423
    Mo95 = 'Mo', 95, 424
    Mo96 = 'Mo', 96, 425
    Mo97 = 'Mo', 97, 426
    Mo98 = 'Mo', 98, 427
    Mo100 = 'Mo', 100, 428
    Tc = 'Tc', None, 431
    Ru = 'Ru', None, 441
    Rh = 'Rh', None, 451
    Rh103 = 'Rh', 103, 452
    Pd = 'Pd', None, 461
    Pd102 = 'Pd', 102, 462
    Pd104 = 'Pd', 104, 463
    Pd105 = 'Pd', 105, 464
    Pd106 = 'Pd', 106, 465
    Pd108 = 'Pd', 108, 466
    Pd110 = 'Pd', 110, 467
    Ag = 'Ag', None, 471
    Ag107 = 'Ag', 107, 472
    Ag109 = 'Ag', 109, 473
    Cd = 'Cd', None, 481
    Cd106 = 'Cd', 106, 482
    Cd108 = 'Cd', 108, 483
    Cd110 = 'Cd', 110, 484
    Cd111 = 'Cd', 111, 485
    Cd112 = 'Cd', 112, 486
    Cd113 = 'Cd', 113, 487
    Cd114 = 'Cd', 114, 488
    Cd116 = 'Cd', 116, 489
    In = 'In', None, 491
    In113 = 'In', 113, 492
    In115 = 'In', 115, 493
    Sn = 'Sn', None, 501
    Sn112 = 'Sn', 112, 502
    Sn114 = 'Sn', 114, 503
    Sn115 = 'Sn', 115, 504
    Sn116 = 'Sn', 116, 505
    Sn117 = 'Sn', 117, 506
    Sn118 = 'Sn', 118, 507
    Sn119 = 'Sn', 119, 508
    Sn120 = 'Sn', 120, 509
    Sn122 = 'Sn', 122, 510
    Sn124 = 'Sn', 124, 511
    Sb = 'Sb', None, 521
    Sb121 = 'Sb', 121, 522
    Sb123 = 'Sb', 123, 523
    Te = 'Te', None, 531
    Te120 = 'Te', 120, 532
    Te122 = 'Te', 122, 533
    Te123 = 'Te', 123, 534
    Te124 = 'Te', 124, 535
    Te125 = 'Te', 125, 536
    Te126 = 'Te', 126, 537
    Te128 = 'Te', 128, 538
    Te130 = 'Te', 130, 539
    I = 'I', None, 541  # noqa: E741
    I127 = 'I', 127, 542
    Xe = 'Xe', None, 551
    Cs = 'Cs', None, 561
    Cs133 = 'Cs', 133, 562
    Ba = 'Ba', None, 571
    Ba130 = 'Ba', 130, 572
    Ba132 = 'Ba', 132, 573
    Ba134 = 'Ba', 134, 574
    Ba135 = 'Ba', 135, 575
    Ba136 = 'Ba', 136, 576
    Ba137 = 'Ba', 137, 577
    Ba138 = 'Ba', 138, 578
    La = 'La', None, 581
    La138 = 'La', 138, 582
    La139 = 'La', 139, 583
    Ce = 'Ce', None, 591
    Ce136 = 'Ce', 136, 592
    Ce138 = 'Ce', 138, 593
    Ce140 = 'Ce', 140, 594
    Ce142 = 'Ce', 142, 595
    Pr = 'Pr', None, 601
    Pr141 = 'Pr', 141, 602
    Nd = 'Nd', None, 611
    Nd142 = 'Nd', 142, 612
    Nd143 = 'Nd', 143, 613
    Nd144 = 'Nd', 144, 614
    Nd145 = 'Nd', 145, 615
    Nd146 = 'Nd', 146, 616
    Nd148 = 'Nd', 148, 617
    Nd150 = 'Nd', 150, 618
    Pm = 'Pm', None, 621
    Sm = 'Sm', None, 631
    Sm144 = 'Sm', 144, 632
    Sm147 = 'Sm', 147, 633
    Sm148 = 'Sm', 148, 634
    Sm149 = 'Sm', 149, 635
    Sm150 = 'Sm', 150, 636
    Sm152 = 'Sm', 152, 637
    Sm154 = 'Sm', 154, 638
    Eu = 'Eu', None, 641
    Eu151 = 'Eu', 151, 642
    Eu153 = 'Eu', 153, 643
    Gd = 'Gd', None, 651
    Gd152 = 'Gd', 152, 652
    Gd154 = 'Gd', 154, 653
    Gd155 = 'Gd', 155, 654
    Gd156 = 'Gd', 156, 655
    Gd157 = 'Gd', 157, 656
    Gd158 = 'Gd', 158, 657
    Gd160 = 'Gd', 160, 658
    Tb = 'Tb', None, 661
    Tb159 = 'Tb', 159, 662
    Dy = 'Dy', None, 671
    Dy156 = 'Dy', 156, 672
    Dy158 = 'Dy', 158, 673
    Dy160 = 'Dy', 160, 674
    Dy161 = 'Dy', 161, 675
    Dy162 = 'Dy', 162, 676
    Dy163 = 'Dy', 163, 677
    Dy164 = 'Dy', 164, 678
    Ho = 'Ho', None, 679
    Ho165 = 'Ho', 165, 680
    Er = 'Er', None, 681
    Er162 = 'Er', 162, 682
    Er164 = 'Er', 164, 683
    Er166 = 'Er', 166, 684
    Er167 = 'Er', 167, 685
    Er168 = 'Er', 168, 686
    Er170 = 'Er', 170, 687
    Tm = 'Tm', None, 691
    Tm169 = 'Tm', 169, 692
    Yb = 'Yb', None, 701
    Yb168 = 'Yb', 168, 702
    Yb170 = 'Yb', 170, 703
    Yb171 = 'Yb', 171, 704
    Yb172 = 'Yb', 172, 705
    Yb173 = 'Yb', 173, 706
    Yb174 = 'Yb', 174, 707
    Yb176 = 'Yb', 176, 708
    Lu = 'Lu', None, 711
    Lu175 = 'Lu', 175, 712
    Lu176 = 'Lu', 176, 713
    Hf = 'Hf', None, 721
    Hf174 = 'Hf', 174, 722
    Hf176 = 'Hf', 176, 723
    Hf177 = 'Hf', 177, 724
    Hf178 = 'Hf', 178, 725
    Hf179 = 'Hf', 179, 726
    Hf180 = 'Hf', 180, 727
    Ta = 'Ta', None, 731
    Ta180 = 'Ta', 180, 732
    Ta181 = 'Ta', 181, 733
    W = 'W', None, 741
    W180 = 'W', 180, 742
    W182 = 'W', 182, 743
    W183 = 'W', 183, 744
    W184 = 'W', 184, 745
    W186 = 'W', 186, 746
    Re = 'Re', None, 751
    Re185 = 'Re', 185, 752
    Re187 = 'Re', 187, 753
    Os = 'Os', None, 761
    Os184 = 'Os', 184, 762
    Os186 = 'Os', 186, 763
    Os187 = 'Os', 187, 764
    Os188 = 'Os', 188, 765
    Os189 = 'Os', 189, 766
    Os190 = 'Os', 190, 767
    Os192 = 'Os', 192, 768
    Ir = 'Ir', None, 771
    Pt = 'Pt', None, 781
    Pt190 = 'Pt', 190, 782
    Pt192 = 'Pt', 192, 783
    Pt194 = 'Pt', 194, 784
    Pt195 = 'Pt', 195, 785
    Pt196 = 'Pt', 196, 786
    Pt198 = 'Pt', 198, 787
    Au = 'Au', None, 791
    Au197 = 'Au', 197, 792
    Hg = 'Hg', None, 801
    Hg196 = 'Hg', 196, 802
    Hg199 = 'Hg', 199, 803
    Tl = 'Tl', None, 811
    Tl203 = 'Tl', 203, 812
    Tl205 = 'Tl', 205, 813
    Pb = 'Pb', None, 821
    Pb204 = 'Pb', 204, 822
    Pb206 = 'Pb', 206, 823
    Pb207 = 'Pb', 207, 824
    Pb208 = 'Pb', 208, 825
    Bi = 'Bi', None, 831
    Bi209 = 'Bi', 209, 832
    Ra = 'Ra', None, 841
    Th = 'Th', None, 851
    Th232 = 'Th', 232, 852
    Pa = 'Pa', None, 861
    U = 'U', None, 871
    U233 = 'U', 233, 872
    U234 = 'U', 234, 873
    U235 = 'U', 235, 874
    U238 = 'U', 238, 875
