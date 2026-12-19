# DBS template

`mni152nlin2009casym_brain_2mm.nii.gz`: MNI152NLin2009cAsym brain-extracted T1w at 2 mm, from TemplateFlow
(`tpl-MNI152NLin2009cAsym_res-02_desc-brain_T1w.nii.gz`). Fixed image for pre-op MRI -> MNI normalisation.

Copyright (C) 1993-2009 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill
University. Permission to use, copy, modify, and distribute this software and its documentation for any purpose and
without fee is hereby granted, provided that the above copyright notice appear in all copies. The authors and McGill
University make no representations about the suitability of this software for any purpose. It is provided "as is"
without express or implied warranty. The authors are not responsible for any data loss, equipment damage, property
loss, or injury to subjects or patients resulting from the use or misuse of this software package.

Reference: Fonov et al., NeuroImage 54(1) 2011; Fonov et al., NeuroImage 47 S102 2009.

# DBS atlas library and SynthMorph (copied from FixeLead)

`atlases/`: FixeLead's library of 77 MNI152NLin2009b/c atlases as surface meshes (`<slug>.json` structure records +
`<slug>.bin` with float32 vertices and normals, uint32 faces and float32 interior sample points; `<slug>_tracts.*` for
atlases with streamlines). `catalog.json` lists them by category; `focus_2026.*` is FixeLead's default (FOCUS 100 µm
subcortex atlas, 164 structures and 154 tracts; `atlas_meshes.*` and `connectome_tracts.*` in FixeLead). Most are
derived from the Lead-DBS atlas collection; each atlas keeps the licence and citation of its original authors, named
in its catalog entry.

`models/synthmorph_fp16.onnx`: the SynthMorph registration network (Hoffmann et al., IEEE TMI 41(3) 2022; Hoffmann
et al., Imaging Neuroscience 2024) in fp16, as shipped by FixeLead. SynthMorph is distributed by the FreeSurfer /
VoxelMorph authors; check their terms before redistributing the weights.
