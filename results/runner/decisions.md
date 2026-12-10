# Automatic decisions

- 2026-12-04 06:03 **lr_cnx**: cnx encoder LR = 5e-05; sweep stable mIoU {'5e-05': 0.4714, '0.0001': 0.4697, '0.0002': 0.4455}
- 2026-12-04 06:03 **lr_pfm**: pfm encoder LR = 5e-05; sweep stable mIoU {'1e-05': 0.4839, '2e-05': 0.4921, '5e-05': 0.5074}
- 2026-12-04 14:48 **sigma**: seed noise σ = 0.0164 from 3 seeds of t1_sf2_r0 
- 2026-12-04 14:48 **winners_cnx**: threshold 0.0164; Δ vs base {'samp': 0.0118, 'lovasz': 0.0164, 'dice': 0.0035, 'wce': -0.0004, 'hed': -0.002, 'geo': -0.0203, 'roicrop': -0.0022, 'ls': 0.0042} -> ['lovasz']
- 2026-12-04 14:48 **winners_pfm**: threshold 0.0164; Δ vs base {'samp': -0.0246, 'lovasz': 0.0007, 'hed': -0.0048, 'roicrop': -0.0625, 'adapter': -0.0018} -> []
- 2026-12-04 21:52 **final_cnx**: cnx final recipe = FULL-auto ['ema', 'lovasz'] (fixed 0.4246993964944359, auto 0.44975123967281483)
- 2026-12-04 21:52 **final_pfm**: pfm final recipe = FULL-auto ['ema'] (fixed 0.4936324691568694, auto 0.49941617161838964)
- 2026-12-05 03:01 **final_sf2**: sf2 final recipe = FULL-fixed ['roicrop', 'samp', 'lovasz', 'hed', 'geo', 'ls', 'ema'] (fixed 0.46426475244069226, auto None)
- 2026-12-08 04:37 **w2_length_pfm**: pfm (LR, epochs) = (5e-05, 6); 3-seed mean stable mIoU {'5e-05/10ep': 0.5065, '5e-05/6ep': 0.5089, '5e-05/15ep': 0.5045, '0.0001/10ep': 0.5126}
- 2026-12-08 08:20 **w2_recipe_pfm**: pfm recipe = base; threshold 0.0134 over base; {'base': 0.5089, 'samp': 0.5021, 'roicrop': 0.5086, 'roicrop+samp': 0.4955, 'lovasz': 0.5075, 'hed': 0.5117, 'adapter': 0.5059, 'adapter+hed+lovasz+ls+roicrop+samp': 0.5112}
- 2026-12-08 08:20 **w2_length_cnx**: cnx (LR, epochs) = (5e-05, 15); 3-seed mean stable mIoU {'5e-05/25ep': 0.4663, '5e-05/15ep': 0.465}
- 2026-12-08 13:04 **w2_final_pfm**: pfm final = recipe; threshold 0.0134 over recipe; {'recipe': 0.5148, 'roicrop512': 0.518, 'ctx1024': 0.5053, 'is50': 0.5153, 'isw3': 0.5092}
- 2026-12-08 13:04 **w2_final_cnx**: cnx final = recipe; threshold 0.0134 over recipe; {'recipe': 0.4761, 'roicrop512': 0.4623, 'ctx1024': 0.475}
- 2026-12-08 13:04 **w2_length_sf2**: sf2 (LR, epochs) = (0.0001, 25); 3-seed mean stable mIoU {'0.0001/25ep': 0.482}
- 2026-12-08 21:20 **w3_lowres_pfm**: threshold 0.0134; D recipe: mIoU 0.5148, In situ IoU 0.0551 (n=3); roicrop512: mIoU 0.5180, In situ IoU 0.0959 (n=3); s0.5: mIoU 0.4965, In situ IoU 0.1251 (n=3); s0.25: mIoU 0.4131, In situ IoU 0.1637 (n=3)
- 2026-12-08 21:20 **w3_lowres_sf2**: threshold 0.0134; D recipe: mIoU 0.5040, In situ IoU 0.1745 (n=3); s0.5: mIoU 0.5291, In situ IoU 0.1898 (n=3); s0.25: mIoU 0.4749, In situ IoU 0.1629 (n=3)
- 2026-12-08 21:20 **w3_upscale_pfm**: threshold 0.0134; parent D: mIoU 0.5148, In situ IoU 0.0551 (n=3); base_up1.5ft3: mIoU 0.5099, In situ IoU 0.0887 (n=3); base_ft3: mIoU 0.5130, In situ IoU 0.0486 (n=3)
