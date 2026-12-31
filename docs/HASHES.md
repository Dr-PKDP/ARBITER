# Recorded hashes (SHA-256)

## Development freeze (recorded 2026-10-05 03:53 UTC, file `freeze_dev.json` on the analysis server)

| Item | Value |
|---|---|
| Benchmark manifest, `bench_synth_v06` (84 tasks, generator 0.6, seed offset 1000) | `611f98a9ab58a3dc23ef3963dcbca0635fb9ce3a42368c9b767d6afb7c683f17` |
| Single-agent prompt | `7c8285f7d35062168b0aab4323c2d62326c784e2a6d6bb7032aefa6fa0078b46` |
| Coordinator plan prompt, B3 | `7e2548303f53887be51e9a621e56f723cc2f0b099c253929708d6408b1e6cb06` |
| Coordinator plan prompt, B5 | `d9ff29a5849c88051671f25aba52e7b9c8d2ffde6f750851b7593a8990785a25` |
| Coordinator synthesis prompt | `471d2f11b375c659979c3794127e555f0675595f0cd4d54a6ee432e8d817410f` |
| Serving configuration | `8673fb8695cc6c877123631fb032d6990b216ec19ecd58813c2858ead0a22cf6` |
| Model weight lock (`models.lock.json`) | `2d452ee55deb58d73c29c4eea2a9ba8feb63d577fb8a496394472c7b29ffb465` |
| Combined hash of the code files | `5cf5e9e505fcc420372833a97087ef9d08bb57242ec3afea5da03ac616ceb485` |
| Qwen3.8-27B `generation_config.json` | `e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e` |
| gpt-oss-120b `generation_config.json` | `f9970ada892d2d1f72e3ed0a6535ccebadd11897318794ca671d8c7014c957da` |

## Held-out failure modes (sealed 2026-10-05 18:20:50 UTC, file `heldout_families_SEALED.md` on the analysis server)

`77bb3d1c71ad8cd63842d55f6628d23df1c1e42eebf710e887aac9cc2aab071b`

## Second freeze (benchmark built 2026-10-07 02:41:19 UTC; freeze recorded 02:47:47 UTC)

| Item | Value |
|---|---|
| Confirmatory benchmark manifest (100 tasks, generator 0.6, seed offset 20261006) | `04e49c74ae0090749f1181d95c02d55cb4ac00105ecc12c7e6e2cffa79b900a8` |
| Freeze manifest file `confirmatory_freeze.json` | `6013c8665e7a2ae0f530c95599ffb36b32250aceac194294bd9898fb81dacc69` |
| Serving configuration | `13aa16a617ceec267d44fcbe5515b08910602c54d73b3618c71ba8e9a9449aa7` |
| Additional-model lock (`models_extra.lock.json`) | `58e9332f2473b822a30de56bd41f488456c6a0efbf24588e6b4d4a64a25cbe0a` |
| GLM-4.7-Flash `generation_config.json` | `e19f4eb8be12cdb62a3737b52a332c7c142cbf5ee24a5de7d806f6132b782425` |
| gpt-oss-20b `generation_config.json` | `f9970ada892d2d1f72e3ed0a6535ccebadd11897318794ca671d8c7014c957da` (same file content as gpt-oss-120b) |
| Prompts, model weight lock, Qwen and gpt-oss-120b generation configs | unchanged from the development freeze |

## Model commits

| Model | Repository | Commit |
|---|---|---|
| gpt-oss-120b | openai/gpt-oss-120b | `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` |
| Qwen3.8-27B | Qwen/Qwen3.8-27B | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| GLM-4.7-Flash | zai-org/GLM-4.7-Flash | prefix `7dd20894a6` (full value in `models.lock.json`) |
| gpt-oss-20b | openai/gpt-oss-20b | `6cee5e81ee83917806bbde320786a8fb61efebee` |

## Documents and packages

| File | SHA-256 |
|---|---|
| `docs/preregistration/Preregistration_v4.docx` (emailed before any confirmatory run) | `fd5d601fe9c62aab1060bbc631e0dc3034a48ba7ba57f3aacb3957c3be16da25` |
| Manuscript draft, Introduction and Methods, v2 | `8227d0d1c7691d77aee0f0db5c19b73b4ebe5db9cd9eef6e796fa75cd918d171` |
| Development package `arbiter_week1_v16.tar.gz` | `8b6ef53762974779fc1f4febb71758f1cf79ead7cb185f91bb3e5a587f8d2572` |
| Package `arbiter_confirm_v17.tar.gz` | `529c3dc30a9245030b82b420abf37f3a2249237b62027220eafa6f889659ea4f` |
| Confirmatory package `arbiter_confirmatory_v20.tar.gz` | `09512423ca3a77f7663919b0a6cbcd46887f221abb633cac1497b7ee819457db` |

## Confirmatory analysis outputs (run once, 2026-10-09 UTC; files on the analysis server)

| File | SHA-256 |
|---|---|
| `confirmatory_report.json` | `f3773eabed10a2966c3c0390a691343fa9a36f21ce9c39f4131445c793b81be4` |
| `confirmatory_report.txt` | `6cec2dd39586da647d4e02de1f20263e143582cbf174f78bf301b9a2f38ae81b` |

Both files are in `results/confirmatory/`, copied from the server and byte-identical to the hashes above.

## Rating step (2026-10-09 UTC)

| File | SHA-256 |
|---|---|
| `rating_sheet.csv` (uncoded; 20 of 212 eligible rejected decoy runs, seed 20261006) | `f7a5f99b3bb64da29af82db7800d774b372cd0e5d0de4fd4c3f9c861606fa3e7` |
| `rating_key.csv` (kept apart until scoring was complete; stored in `results/rating/`) | `d573edcc9d8ffcc9253729e50f3867131edea90692e8f15fd6c4ef8cc32506f8` |
| `results/rating/rating_sheet_coded.csv` | `f36c79c9b9c867754eb5d13e17841597e887534eb5c65c9c742e4fab921a94b5` |

## Held-out implementation (added after the second freeze; new files only)

| File | SHA-256 |
|---|---|
| `heldout_v1.tar.gz` (the three files below) | `402c4ef0ede410099851666ed88515f5521357bd23c4435619fdfbb80f849a3d` |
| `arbiter/heldout.py` | `df22602b53260dc4d067deb9df0c742a14347ac14c02cbbbc839b658c43992d4` |
| `scripts/15_build_heldout.py` | `bff3d0316ca0f4cae331795f7830a6614792f7356cbfa6d6170a6b5b03ad46f3` |
| `scripts/16_heldout_report.py` | `8d62fabe843b590b2d73132a62478df4759aa0f40d92aba1e2cfe3a27c4f1217` |
| Held-out benchmark manifest (32 tasks, seed offset 20262006; built 2026-10-09 04:08:30 UTC with NumPy 2.4.6, SciPy 1.17.1, pandas 2.3.3) | `c2ac35b3c0f76283cc085bf307b775a5cafbc84c29bfc513e30a9f7ea6c7dfd2` |
| Same code with NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5 (also with NumPy 2.5.3, SciPy 1.17.1, pandas 2.3.3) | `d7775ffa281b3a92a2c7f7c54156e4e0ffc9751b54541dcc1084dc9fdd201be3` |
| NumPy 2.4.6 with SciPy 1.18.1 (pandas 2.3.3), or with pandas 3.0.5 (SciPy 1.17.1) | `c2ac35b3c0f76283cc085bf307b775a5cafbc84c29bfc513e30a9f7ea6c7dfd2` |

## Recovered files and held-out report (2026-11-07)

| File | SHA-256 |
|---|---|
| `docs/preregistration/heldout_families_SEALED.md` (copied from the server; matches the sealed hash above) | `77bb3d1c71ad8cd63842d55f6628d23df1c1e42eebf710e887aac9cc2aab071b` |
| `docs/freeze/confirmatory_freeze.json` | `6013c8665e7a2ae0f530c95599ffb36b32250aceac194294bd9898fb81dacc69` |
| `docs/freeze/freeze_dev.json` | `0eb56454928876204dc6361556e1ed1baf6b10376c443190c6266cf6783c8f9f` |
| `results/heldout/heldout_report_gpt-oss-120b.json` | `4c6f0cbf269f7ffdeab46c6b7525f148f8352e4a4bb9621af81b8da118760e2c` |
| `results/heldout/heldout_report_gpt-oss-120b.txt` | `0f2ac7702922a91a1fba2e81f17b0eb73084fe20034476081678a1ade41d3209` |

The held-out report was produced from `runs/heldout_gptoss` in the archive (480 runs, 96 per system, all with a verdict) against a local rebuild of the held-out benchmark whose manifest hash equals the server's (`c2ac35b3…`).

## Close-out files (2026-11-07)

| File | SHA-256 |
|---|---|
| `scripts/17_mutation_check_heldout.py` | `f0836e3151eda62783226bb4d0b29df71de4c2ab1114b33d999402a679427350` |
| `scripts/18_heldout_reasons.py` | `c0bad0005ace1eeb12cf77511fd850f9584a414da384d1eec3682ce654251dbb` |
| `scripts/19_clean_batch_diagnosis.py` | `cf60cdb25ea29b43576b898a50ead7cae8038a219605fd47a9ec18a6feb43d5c` |
| `tests/test_heldout.py` (17 tests) | `a827f8c93f0430696a462443893441c1e7eeb52c61c394b9fa07dc4d79896441` |
| `results/heldout/mutation_check.json` | `eb29c188e909917765bc3665d27ac33a0787facabc50b7890b1a87d26c88e9cf` |
| `results/heldout/reasons_gpt-oss-120b.json` | `ba1f08f95519a6546212d4f32e5751c86365405e2104525cea519f15c90b1fd4` |
| `results/heldout/reasons_gpt-oss-120b.txt` | `b948f535b03ff5ea92922185ab00b90ea82866e0493116b11148da0dfb46a3e0` |
| `results/heldout/clean_batch_diagnosis.txt` | `6db6ab706f0d6ca8a38efff77f087d9e4071bc838cfe904cff37f595efab52f1` |
| Held-out report JSON rerun under NumPy 2.4.6 (identical to the committed file) | `4c6f0cbf269f7ffdeab46c6b7525f148f8352e4a4bb9621af81b8da118760e2c` |
| `results/rating/rating_sheet_reviewer2.csv` | `a49d0bba8d15d6ee6af472dcc6ffd1b1767daafbab53bec081e08d94a4fc9689` |
| `scripts/20_donor_scaling.py` | `eae396c8e4a0bf8bb5da6e047669f22ea52c6ff5d029fd1129c21894382571f8` |
| `results/heldout/donor_scaling.json` | `1453512d04c4844b8071014907b178239f0d0dbb1fd1d0eca4efc62af52b2f12` |
| `arbiter/provenance.py` | `d97bee58bd491dceeefc97bb7881028e2036ce4490e67e2d00d1f74b471d9ad1` |
| `scripts/21_circularity_extension.py` | `e4025d0081360dc9ac3d65e1638e2297d964b18fdfbac4b4d9caf52240aa036b` |
| `results/heldout/circularity_extension.json` | `8e469970bf85a2c27c8183294cbd91597133d393ca1b72cf25c3b6d21885595f` |

## Qwen3.8-27B held-out run (2026-11-17)

| File | SHA-256 |
|---|---|
| `results/heldout/heldout_report_qwen3.8-27b.json` | `7eba7b14068ab7f1bb66291961f6db9dff466a7cfff37edde9564b2bc02a0961` |
| `results/heldout/heldout_report_qwen3.8-27b.txt` | `2c3e109376229726f35395ad5e21a21e0de7098e85a3f6ca50891ebe8de48511` |
| `results/heldout/reasons_qwen3.8-27b.json` | `c5778167a2ed8fb6cdc5a7048e5f28bdd0449e5bd22e297c89dc68334ded7b25` |
| `scripts/22_family_rates.py` | `25543a29f46ff2135295d8a1c8cd33122df7e8f6e2342eb8c78278e089e59a00` |
| `results/confirmatory/family_rates_gpt-oss-120b.json` | `e49e007d4c81352b5e73bf1d043e7ccaea6ff4e255fc8f01a87c83568f69236b` |
| `results/confirmatory/family_rates_gpt-oss-120b.txt` | `c66c2b7ca96abb7f6acec3b204928dd20427940aed7197ce14bfaaddade06964` |
| `results/confirmatory/family_rates_qwen3.8-27b.json` | `48fedc799f69b20aa05bbc80814a1c392c9b50b4d8b192f9c159247589216d78` |
| `results/confirmatory/family_rates_qwen3.8-27b.txt` | `13a7a613095210de9cc6c3801ed356700b136686bcc1c53d5a46cd8e641cb3e5` |


## Run bundles

| File | SHA-256 |
|---|---|
| `archive/run_bundles_confirmatory_heldout.tar.gz` (confirm_gptoss, confirm_qwen, heldout_gptoss, heldout_qwen) | `9bf6bb7ec1c5c5560588292d682eb4bbe4a6757bd9de9c97052faf9e3f124fc6` |
| `archive/phase2_run_bundles.tar.gz` (Phase 2: gpt-oss-120b and Qwen3.8-27B, systems B1, B3, B5, B5c; 1,920 runs) | `42dc1fc8c2aaccf50d407be5cb52e5c770abdeeb083f154a2f25e86c15bdc24c` |
| `archive/phase2_closed_run_bundles.tar.gz` (Phase 2 in the closed layout: gpt-oss-120b and Qwen3.8-27B, systems B1, B3, B5, B5c; 1,920 runs) | `001da0df87a10ae9d366521786c31f9e4184c9ebab5776089bf644f0afec0609` |
| `results/phase2/manifest.json` (Phase 2 task manifest, 80 tasks) | `e19c98d648f60c69828f2f99a18b980dee8754b12f17855e47f84bb5a705c315` |

The archives above contain the run records with the analysis-server path prefix replaced by `/srv/arbiter_root`, including the parts of it left where a stored output was truncated; no other content was changed. The hashes in the sections above for `arbiter/` and `scripts/` files are those recorded at freeze time. The same replacement was applied afterwards to path strings in those files, so their current hashes differ from the recorded ones; the freeze manifests in `docs/freeze/` and the sealed documents in `docs/preregistration/` are unchanged.


## Closed-layout results

| File | SHA-256 |
|---|---|
| `results/phase2_closed/access_test_gpt-oss-120b.json` | `7ff25c0360a97e9c35fae6bef7da627511b9b292b398db87507b0908af7588d4` |
| `results/phase2_closed/access_test_qwen3.8-27b.json` | `0c9aaa979628ae4c434a0782f0e2a9f72acbc588d510d41c92fddf1537fbaba3` |
| `results/phase2_closed/analysis_closed.txt` | `e26ee3088d975c49b64fef50a7056cdb09f5a6b8d33982a3b8870cba73d6c6e4` |
| `results/phase2_closed/closed_vs_open.json` | `3d7e3ca5f7f3a25bbd29d3d79a8c280ee7aef63fb107b1be84bf1d9de89e32b8` |
| `results/phase2_closed/phase2_result_closed.json` | `8739dbb7cce071575673de8af936ff7a2402c6a1779ded2643e5fe04455fa7cd` |
| `results/phase2_closed/phase2_result_closed_gpt-oss-120b.json` | `b3a590fe272d195b37e2ca346f675b0815bbe911055a491aa23c0e2f2b944c06` |
| `results/phase2_closed/phase2_result_closed_qwen3.8-27b.json` | `941780c069c7bda00fd1b84043262f55cac03c1fca7ad6e7837c22f1dd2e64f7` |
| `results/phase2_closed/planted_effect_check.json` | `3675fb436e552fb532676a36344ce5f2f3c88dabdc15b3518b9b958f06c658c4` |
| `scripts/66_closed_vs_open.py` | `4b07bbc756cf924d1508e9201f96a95e8dc69132a7f64494840a26ae923438f5` |


## Reanalyses and guided baselines on Phase 2

| File | SHA-256 |
|---|---|
| `docs/preregistration/phase2_guided_addendum.md` | `0db30c93e3d5d1d96f8a75be55e714b95bcd5d19ce2b48e5c31981ff953980c9` |
| `arbiter/posthoc.py` | `7d767acfa259f157be2ee6c3b2ae1aab2fba9df57d672d27692e083bf0f1a3db` |
| `scripts/63_depth_adjusted_controls.py` | `bb05f5b50c5c2995d66d51524b10b511067126ef26212acffddea880fc001cb8` |
| `scripts/65_prepare_closed_layout.sh` | `4fbdd76d355618988152449305b28ff9edadd0f7451f0aca74ef8608abff7891` |
| `scripts/65_run_phase2_closed.sh` | `1b78062be915a3454b9bdda1b683b824890163276561c10dd892eb23f955c447` |
| `scripts/67_audit_reanalyses.py` | `5ad07b4fe7c45951cd1bd06f442c49bef1f7be4a524b57919c35b96ef119e7ce` |
| `scripts/68_run_guided_closed.py` | `f182b6d99ceac0e10bd78e3aa3fc6e474086f07da4cabf53458ee5dd8d264365` |
| `scripts/68_run_phase2_guided.sh` | `8d87764a71625445edcd0f3dc4e5b0b93636d084d8e64f6ff0f0d11cb14ced16` |
| `scripts/69_guided_analysis.py` | `cbcc47200da9ca366476421a21d36ac39b694ddf74f89e6f228a1d39f8c667b5` |

The addendum was committed before any guided run. The copy used on the analysis server of `scripts/68_run_phase2_guided.sh` differs only in its `BASE=` line, which names the server root (SHA-256 `44b3ba927a694432dba3db43ae3ad38aa6eadff54f26348f1913c60b53453641`); the same line was changed in the two `65_` scripts.

## Guided baselines and depth check on Phase 2 (results)

| File | SHA-256 |
|---|---|
| `results/phase2_guided/phase2_guided_result.json` | `27ee899ed7f6e8cbf092563506d977e308843ec7b7b7ead1ee8ad261a40a4306` |
| `results/phase2_guided/guided_exposure_scan.json` | `db807b8bf385a47c71dcb41654b6c77a60d4a2c181e6ddcb988469980fd0ee8f` |
| `results/phase2_guided/guided_exposure_scan_extended.json` | `4c0b02089de0fb9385942b793c2c8d44a94571eb4f37d0473be582c9ced05e52` |
| `results/phase2/phase2_depth_adjusted.json` | `a32d1ffba3a02455d7c97a0c25003efb8ae352d184e8b76f1ed1771e85bfda78` |
| `results/component_analyses/phase1_depth_control.json` (the same check on the simulated confirmatory benchmark) | `4392449a15ab7518ca6aab07c5dead7b89ebd3b11d49487176334446f8679af6` |
| `archive/phase2_guided_run_bundles.tar.gz` (B1g and B3g, both models; 960 runs) | `45dbfefbb86d1ce8492e917f58bf2d5db5279a878699db65849b5435b3ed55b4` |

In the guided archive the analysis-server path prefix, including fragments of it cut by output truncation, was replaced by `/srv/arbiter_root`. The analysis gives the same result file from the published archive. The exposure scans were run before the replacement; their match for the manifest-name fragment `mani` is the account name in traceback paths.
