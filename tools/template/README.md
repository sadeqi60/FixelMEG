# Template brain

`web/template/brain.{json,bin}` is the brain the app shows before a subject's own MRI is processed. It is made by the
app itself: load the MNI152NLin2009cAsym 1 mm T1 (TemplateFlow, `tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz`) on the
MRI step with mesh quality "draft", build the anatomy, then run `build.js` in the browser console. It downloads the two
files: cortex and deep-structure meshes quantised to 16 bits, with the Desikan-Killiany region of every vertex.

The MNI152 NLin 2009c template is copyright (C) 1993-2009 Louis Collins, McConnell Brain Imaging Centre, Montreal
Neurological Institute, McGill University. Permission to use, copy, modify and distribute is granted without fee, with
the copyright notice.
