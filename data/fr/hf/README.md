---
language:
- fr
task_categories:
- text-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: train.parquet
  - split: validation
    path: validation.parquet
  - split: test
    path: test.parquet
---

# Dataset francophone : texte humain contre texte généré par IA

Segments de travaux académiques authentiques (label 0) et versions générées par des modèles de langage
sur le même sujet (label 1). Découpage par document source : aucun document n'est partagé entre ensembles.

| Ensemble | Documents | Humain | IA |
|---|---|---|---|
| test | 75 | 75 | 75 |
| train | 348 | 348 | 348 |
| validation | 75 | 75 | 75 |

| Générateur | Textes |
|---|---|
| humain | 498 |
| claude-opus-5-5 (Claude Code) | 300 |
| ollama:llama3.2:3b | 198 |

| Type de consigne | Textes |
|---|---|
| aucun | 498 |
| synthese | 100 |
| fidele | 100 |
| reformulation | 100 |
| formel | 99 |
| etudiant | 99 |

Répartition par dossier de l'arborescence source :

| Dossier | Documents | Humain | IA | Ensembles |
|---|---|---|---|---|
| BD2026UAM | 118 | 118 | 118 | test, train, validation |
| BD2026UAM/dossier_03bc5043e8 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_03f39b4c15 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_0f7b897273 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_11ebabb71d | 1 | 1 | 1 | train |
| BD2026UAM/dossier_1373a4761b | 1 | 1 | 1 | train |
| BD2026UAM/dossier_168de76e33 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_1781966fb3 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_2337e9205c | 1 | 1 | 1 | train |
| BD2026UAM/dossier_2b3e120bc0 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_2c4e77a7a7 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_3b53f6ce54 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_424250af53 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_56e98f34c9 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_5b902f0310 | 1 | 1 | 1 | test |
| BD2026UAM/dossier_5d8cdfc3d0 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_68b773c5e4 | 1 | 1 | 1 | validation |
| BD2026UAM/dossier_69fd48a2b4 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_6b84dd1b09 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_6e2bcd1206 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_897b34857a | 2 | 2 | 2 | validation |
| BD2026UAM/dossier_90c3c73bb6 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_aae216e9f0 | 3 | 3 | 3 | validation |
| BD2026UAM/dossier_af472e8c24 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_b4b96bea58 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_b56332b9dd | 1 | 1 | 1 | test |
| BD2026UAM/dossier_b9b9e19127 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_c9a892df9f | 2 | 2 | 2 | test |
| BD2026UAM/dossier_db0f02ea92 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_e0e3fe0c2a | 1 | 1 | 1 | train |
| BD2026UAM/dossier_f021e53fa7 | 1 | 1 | 1 | train |
| BD2026UAM/dossier_ffddf1f289 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Chimie | 1 | 1 | 1 | train |
| THESE_BD_UAM/DEPOT 2014- 2019 | 14 | 14 | 14 | test, train, validation |
| THESE_BD_UAM/DEPOT 2020 | 15 | 15 | 15 | test, train, validation |
| THESE_BD_UAM/DEPOT 2021 | 31 | 31 | 31 | test, train, validation |
| THESE_BD_UAM/DEPOT 2022 | 10 | 10 | 10 | test |
| THESE_BD_UAM/DEPOT 2023 | 14 | 14 | 14 | test, train, validation |
| THESE_BD_UAM/DEPOT 2024 | 6 | 6 | 6 | validation |
| THESE_BD_UAM/Geographie | 3 | 3 | 3 | test |
| THESE_BD_UAM/Informatique | 2 | 2 | 2 | test |
| THESE_BD_UAM/Lettres, Arts, Sciences de l’Homme et de la Société | 36 | 36 | 36 | test, train, validation |
| THESE_BD_UAM/Medecine/dossier_0159deb1b4 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_01eb543de4 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_023f702c5f | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_027145b05d | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_03a88d22ae | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_03bed2b247 | 2 | 2 | 2 | validation |
| THESE_BD_UAM/Medecine/dossier_08234d40e8 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_093be410a3 | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_0b9a3d61be | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_0be1b6d6db | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_0dd205a165 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_0e56182968 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_0f749e80d5 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_116fbf2058 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_1932f91aa3 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_1a5a1da554 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_1ab7f00a07 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_1c0c80fc3e | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_1c8ff5b712 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_1ea5bf2d82 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_200a3d07cc | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_209088f443 | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_224af16bff | 2 | 2 | 2 | validation |
| THESE_BD_UAM/Medecine/dossier_22e4659b63 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_24623bfacc | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_24da90a748 | 2 | 2 | 2 | validation |
| THESE_BD_UAM/Medecine/dossier_2560b688e0 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_2cbadef99d | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_2e527cd41a | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_2eb2f70930 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_2f681d92a2 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_3015f2acfd | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_308122a5cd | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_309633df5f | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_30c5c25be1 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_310188e18b | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_31bfc33457 | 2 | 2 | 2 | test |
| THESE_BD_UAM/Medecine/dossier_346c2b74e1 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_3493254dee | 2 | 2 | 2 | test |
| THESE_BD_UAM/Medecine/dossier_34e64fc445 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_35aa700961 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_361216636c | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_370d2205e2 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_37a5f0853c | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_37f449cb0c | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_386f9ad066 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_3ab0993993 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_3adfc1e90d | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_3c6f4dd0ab | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_3f95bbde2b | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_4100cbd323 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_4425caf46b | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_494b665e6c | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_4adaa373df | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_4bce2c8a3c | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_4c71a0ae51 | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_51920e73b8 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_538225d494 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_564bbd457b | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_568efaad5c | 2 | 2 | 2 | test |
| THESE_BD_UAM/Medecine/dossier_5694fdd730 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_59b98d4072 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_5a3160c966 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_5ae35cb1b4 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_5f41057778 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_60af4431a5 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_62c756493e | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_632a6cc8c6 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_63bc865e61 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_6565577e26 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_6606f3c1f1 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_68385dcd57 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_6849b490af | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_6905c5f898 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_69cdc86ed0 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_69d3c1226c | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_6a8038dbad | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_6c038fbb65 | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_6c0edaa325 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_6e6c697e35 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_6f26049fc7 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_6f44312837 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_7051340def | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_70a6279e2c | 4 | 4 | 4 | validation |
| THESE_BD_UAM/Medecine/dossier_7149e8323e | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_724e9a62cb | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_748dd71145 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_7639e7574a | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_7709e1c8d3 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_77294e4488 | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_775512fd72 | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_77e0b2f8a8 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_78c042eb1c | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_79cfbeebc2 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_7a8177f4f4 | 2 | 2 | 2 | validation |
| THESE_BD_UAM/Medecine/dossier_7be527cfdf | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_7ce51b0d3b | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_7eaa5fd36d | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_7fb7eb860e | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_80a45a6a6e | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_8143bd51d9 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_81eaa73567 | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_8296756dd7 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_8331a76ec3 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_860225cf2b | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_8964c263ba | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_8a1b0f6feb | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_8a3904fb11 | 2 | 2 | 2 | validation |
| THESE_BD_UAM/Medecine/dossier_8b61368020 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_8da488b487 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_8ecf436417 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_938bea2838 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_93e84e2e28 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_9572097c1f | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_97c9716996 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_98366b13c6 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_9fda715e54 | 2 | 2 | 2 | test |
| THESE_BD_UAM/Medecine/dossier_a15626b380 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_a1b7e67256 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_a3f7bd8eec | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_a55ff3832c | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_a57e5882ca | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_a751e1d9d5 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_a95969c40c | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_ada0881355 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_adf1f5a6c7 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_af6646331a | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_b0c4c0cd4e | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_b1930c8173 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_b440eedcf4 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_b6740925af | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_b7d9144b55 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_bb413cd933 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_bbded6af9d | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_bc8b788652 | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_bca6a2d2e0 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_bd466e0323 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_bd6fe1cb7f | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_bdf99633d0 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_bf9608f887 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_c18d2fc026 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_c19b2d306c | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_c1c2b72645 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_c34941c439 | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_c556a17f75 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_c62bcdcc4f | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_c65e3e9290 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_c6bde9acf1 | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_c854ae4cba | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_c96e07dd55 | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_cbc5c5bcb5 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_cc8f7f8fe7 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_ce4e0ad18d | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_cedd31365c | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_d17819eaf8 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_d1cfa57c71 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_d31ca1c4b6 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_d6ee8d0bac | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_d77fbda7a7 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_d908fd79b6 | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_dac526d09b | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_db5fc9184f | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_dbf6824005 | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_de0ed241db | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_de90ed55b3 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_df01d9f965 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_e00495bcea | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_e1bd48116f | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_e1d0086f67 | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_e3a652fa7b | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_e50ddc8c48 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_e5938d9d1e | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_e5f8ea1324 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_e786c85500 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_e9df66c951 | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_e9e16f64dc | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_ea2eaafda9 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_ebb4bf2f6f | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_ebf0971aff | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_ec84ccd961 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_ec8a463a67 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_ed571056a6 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_ed601fd72a | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_edc88e260d | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_edfc4737fa | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_ee68a3b08e | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_efbd27e2db | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_f024e1dfc3 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_f02ed93b54 | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_f265c57289 | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_f30a209608 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_f577e658c1 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_f6502e9890 | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_f7d10ee468 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_f7e16957a1 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_f80456d5e3 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_f9d3b9929a | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_faa2303976 | 1 | 1 | 1 | train |
| THESE_BD_UAM/Medecine/dossier_fd56f625b7 | 1 | 1 | 1 | validation |
| THESE_BD_UAM/Medecine/dossier_fde2fc90a7 | 1 | 1 | 1 | test |
| THESE_BD_UAM/Medecine/dossier_fee65ca89e | 1 | 1 | 1 | validation |

Longueur moyenne : 359.7 mots (humain), 331.7 mots (IA).

## Audit des raccourcis

Une régression logistique qui ne voit que des indices de forme (chiffres, majuscules, parenthèses, ponctuation,
longueur…) distingue humain et IA avec une AUC de **0.823** (498 paires,
validation croisée groupée par paire) ; **0.784** une fois chiffres et parenthèses
neutralisés. Tout détecteur entraîné sur ce dataset doit être comparé à cette ligne de base.

| Indice | AUC seul |
|---|---|
| parentheses | 0.807 |
| majuscules | 0.716 |
| chiffres | 0.690 |
| ponctuation | 0.671 |
| mots | 0.656 |
| longueur_mot | 0.595 |
| mots_par_phrase | 0.571 |
| guillemets | 0.554 |
| paragraphes | 0.549 |

Colonnes : `text`, `label` (0 = humain, 1 = IA), `source_file` (chemin relatif ; noms de dossiers et de fichiers
remplacés par des pseudonymes stables, la collection et la discipline étant conservées), `source_dir`, `parent_dir`,
`dir_level_1`, `dir_level_2`, `dir_depth` (position dans l'arborescence), `generator_model`, `prompt_type`, `char_count`,
`word_count`, `pair_id` (relie un segment humain et sa version IA), `chunk_index`, `extraction_method`.
