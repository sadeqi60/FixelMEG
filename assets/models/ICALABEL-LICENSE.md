# ICA classifier networks

`ICLabelNet.onnx` and `megnet.onnx` are copied unchanged from mne-icalabel 0.10.0
(`mne_icalabel/iclabel/network/assets/ICLabelNet.onnx`, `mne_icalabel/megnet/assets/megnet.onnx`).
FixelFellow runs them with its own ONNX interpreter (crates/fxcore/src/fm/onnx.rs).

SHA-256:

    b7dc72bc3fa5960b2843fc6d5ba60add842b0a240c6371598be09b595182c04b  ICLabelNet.onnx
    1a6a5b7ac025c35a30534d5687f7123bdd93fa50e0946f5d1f547686ba3574f2  megnet.onnx

ICLabel: Pion-Tonachini, Kreutz-Delgado & Makeig (2019), NeuroImage 198:181-197.
MEGnet: Treacher et al. (2021), NeuroImage 241:118402.

License of the files (mne-icalabel):

    BSD 3-Clause License
    
    Copyright (c) 2022, MNE
    All rights reserved.
    
    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions are met:
    
    1. Redistributions of source code must retain the above copyright notice, this
       list of conditions and the following disclaimer.
    
    2. Redistributions in binary form must reproduce the above copyright notice,
       this list of conditions and the following disclaimer in the documentation
       and/or other materials provided with the distribution.
    
    3. Neither the name of the copyright holder nor the names of its
       contributors may be used to endorse or promote products derived from
       this software without specific prior written permission.
    
    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
    AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
    IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
    DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
    FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
    DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
    SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
    CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
    OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
