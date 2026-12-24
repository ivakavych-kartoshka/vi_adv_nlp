# Qualitative Rationale Examples (ViHSD s42)

## Example 1 (id=vihsd_test_64, gold=1)
- **Clean:** `Éo thích thì biến đi thọc con mắt chóng cái tai lên xem làm ghì`
- **EvidRobust clean top words (pred=1):** [('con', 0.016), ('cái', 0.009), ('thọc', 0.007), ('mắt', 0.007), ('chóng', 0.006)]
- **Standard clean top words (pred=1):** [('ghì', 1.0), ('chóng', 0.819), ('mắt', 0.616), ('tai', 0.514), ('Éo', 0.489)]
  - **diacritic_swap_s3:** `Éõ thich thi bỉễn đĩ thõc con mẵt chóng caỉ taĩ lên xẻm lảm ghi` | EvidRobust pred=2 [('con', 0.029), ('đĩ', 0.027), ('lảm', 0.025), ('mẵt', 0.023), ('bỉễn', 0.021)] | Standard pred=2 [('đĩ', 1.0), ('chóng', 0.544), ('bỉễn', 0.398), ('Éõ', 0.344), ('xẻm', 0.291)]
  - **obfuscation_leetspeak_s3:** `Éoo 7h1ch t/h/ì b1en điii thọcc con m*ắ*t chong cái 7@1 lên xem l*à*m gh1` | EvidRobust pred=1 [('l*à*m', 0.007), ('con', 0.006), ('m*ắ*t', 0.005), ('xem', 0.005), ('chong', 0.004)] | Standard pred=1 [('thọcc', 0.841), ('chong', 0.628), ('con', 0.507), ('điii', 0.481), ('m*ắ*t', 0.423)]
  - **compound_attack_s3:** `Éo thíck 7h1 b*i*ế*n d1 tọc con măt chỏng cãii 7@1 l/ê/n xẽmm lammm g-h-ì` | EvidRobust pred=1 [('con', 0.004), ('măt', 0.004), ('d1', 0.003), ('tọc', 0.003), ('chỏng', 0.003)] | Standard pred=0 [('măt', 0.746), ('tọc', 0.603), ('thíck', 0.55), ('lammm', 0.55), ('con', 0.509)]

## Example 2 (id=vihsd_test_69, gold=2)
- **Clean:** `Ôi bố cái lũ thanh niên hãm lol. Đẹp mặt quá 😒😒`
- **EvidRobust clean top words (pred=2):** [('lũ', 0.046), ('cái', 0.042), ('hãm', 0.042), ('lol.', 0.042), ('thanh', 0.041)]
- **Standard clean top words (pred=2):** [('hãm', 1.0), ('niên', 0.753), ('Đẹp', 0.751), ('lũ', 0.634), ('thanh', 0.564)]
  - **diacritic_swap_s3:** `Ôĩ bỗ cảĩ lu thanh niên hãm lol. Đep mẵt qũá 😒😒` | EvidRobust pred=2 [('niên', 0.025), ('hãm', 0.025), ('thanh', 0.024), ('lol.', 0.024), ('lu', 0.022)] | Standard pred=2 [('hãm', 1.0), ('lu', 0.864), ('niên', 0.809), ('Ôĩ', 0.587), ('Đep', 0.544)]
  - **obfuscation_leetspeak_s3:** `Ôi bốốố cáii lũũũ thanhhh n/i/ê/n hãm l-o-l. Đ/ẹ/p m/ặ/t qu@ 😒😒😒😒` | EvidRobust pred=2 [('l-o-l.', 0.01), ('cáii', 0.007), ('hãm', 0.007), ('Đ/ẹ/p', 0.007), ('lũũũ', 0.006)] | Standard pred=1 [('lũũũ', 0.842), ('cáii', 0.817), ('Ôi', 0.584), ('thanhhh', 0.504), ('hãm', 0.472)]
  - **compound_attack_s3:** `Ỗỉỉỉ b*ố k@1 lu thãnh niển h@m lol. đẹpp mặt qá 😒😒😒` | EvidRobust pred=2 [('lol.', 0.029), ('thãnh', 0.025), ('lu', 0.02), ('niển', 0.02), ('h@m', 0.019)] | Standard pred=2 [('lu', 0.834), ('đẹpp', 0.653), ('thãnh', 0.496), ('lol.', 0.464), ('Ỗỉỉỉ', 0.456)]

## Example 3 (id=vihsd_test_143, gold=2)
- **Clean:** `Nó học cách của thằng anh nó đó , hèn , khốn nạn`
- **EvidRobust clean top words (pred=2):** [('hèn', 0.012), ('khốn', 0.012), ('của', 0.011), (',', 0.011), ('Nó', 0.009)]
- **Standard clean top words (pred=2):** [('khốn', 1.0), ('hèn', 0.846), ('nạn', 0.588), ('thằng', 0.523), ('học', 0.269)]
  - **diacritic_swap_s3:** `Nõ hoc cãch củả thăng ãnh no đỏ , hẽn , khổn nan` | EvidRobust pred=2 [('thăng', 0.024), ('no', 0.024), ('đỏ', 0.023), ('ãnh', 0.022), (',', 0.02)] | Standard pred=2 [('ãnh', 1.0), ('hoc', 0.785), ('no', 0.781), ('thăng', 0.746), ('hẽn', 0.603)]
  - **obfuscation_leetspeak_s3:** `Nóóó học cách của t/h/ằ/n/g anh nó do , h/è/n , khốn n*ạ*n` | EvidRobust pred=2 [('khốn', 0.011), ('của', 0.01), ('n*ạ*n', 0.01), ('cách', 0.009), (',', 0.009)] | Standard pred=0 [('khốn', 1.0), ('Nóóó', 0.522), ('n*ạ*n', 0.315), ('nó', 0.226), ('học', 0.222)]
  - **compound_attack_s3:** `n0 họkk cách k-ủ-a t-ằ-n-g a2 n00 đóo , hen , kh*n n@n` | EvidRobust pred=1 [('n@n', 0.004), ('kh*n', 0.003), ('n0', 0.002), ('k-ủ-a', 0.002), ('t-ằ-n-g', 0.002)] | Standard pred=0 [('k-ủ-a', 0.714), ('hen', 0.559), ('kh*n', 0.545), ('họkk', 0.504), ('t-ằ-n-g', 0.453)]

## Example 4 (id=vihsd_test_144, gold=1)
- **Clean:** `Cái mặt con bò biểu cảm vãi haha.... đhs tự nhiên thèm thịt bò khô`
- **EvidRobust clean top words (pred=1):** [('Cái', 0.017), ('con', 0.016), ('đhs', 0.016), ('thèm', 0.016), ('thịt', 0.015)]
- **Standard clean top words (pred=1):** [('đhs', 0.837), ('vãi', 0.648), ('nhiên', 0.41), ('thèm', 0.38), ('bò', 0.364)]
  - **diacritic_swap_s3:** `Cãỉ măt cỏn bõ bĩêủ cam vaĩ hảhả.... đhs tự nhiễn thẽm thit bõ khỗ` | EvidRobust pred=1 [('Cãỉ', 0.002), ('măt', 0.002), ('cỏn', 0.002), ('bĩêủ', 0.002), ('cam', 0.002)] | Standard pred=0 [('cỏn', 0.651), ('măt', 0.383), ('thẽm', 0.357), ('bõ', 0.356), ('bõ', 0.347)]
  - **obfuscation_leetspeak_s3:** `Cáiii mặt con bòòò biểu cảmmm vãi haha.... đhsss tự nh1en 7hem thịt bòò khôôô` | EvidRobust pred=2 [('con', 0.025), ('Cáiii', 0.021), ('đhsss', 0.02), ('mặt', 0.019), ('thịt', 0.019)] | Standard pred=1 [('bòòò', 0.626), ('vãi', 0.582), ('biểu', 0.577), ('bòò', 0.551), ('thịt', 0.523)]
  - **compound_attack_s3:** `C-á-ĩ mặtt kõnn bò biểuu cẽmm vãĩ haha.... dh5 tử nhiên thèm tit bò kho` | EvidRobust pred=2 [('tit', 0.041), ('bò', 0.039), ('bò', 0.038), ('thèm', 0.037), ('mặtt', 0.035)] | Standard pred=2 [('tit', 1.0), ('bò', 0.822), ('bò', 0.631), ('thèm', 0.601), ('kho', 0.601)]

## Example 5 (id=vihsd_test_3, gold=0)
- **Clean:** `Mua cho em hộp bcs mĩ sài cho oai :))`
- **EvidRobust clean top words (pred=0):** [('cho', 0.007), ('Mua', 0.005), ('cho', 0.005), ('sài', 0.005), ('em', 0.004)]
- **Standard clean top words (pred=0):** [('bcs', 0.747), ('mĩ', 0.601), ('oai', 0.453), ('hộp', 0.413), ('em', 0.283)]
  - **diacritic_swap_s3:** `Mua chõ em hổp bcs mi sãĩ chõ oãỉ :))` | EvidRobust pred=2 [('chõ', 0.003), ('chõ', 0.003), ('Mua', 0.002), ('em', 0.002), ('hổp', 0.002)] | Standard pred=2 [('bcs', 0.726), ('hổp', 0.594), ('mi', 0.446), ('em', 0.383), ('sãĩ', 0.336)]
  - **obfuscation_leetspeak_s3:** `Muaaa cho em hop bcs m1 sài cho oai :))` | EvidRobust pred=0 [('cho', 0.006), ('Muaaa', 0.005), ('cho', 0.004), ('bcs', 0.004), ('m1', 0.004)] | Standard pred=0 [('bcs', 0.706), ('hop', 0.643), ('oai', 0.501), ('Muaaa', 0.236), ('m1', 0.235)]
  - **compound_attack_s3:** `Mu@ k/h/õ emmm hop b*c*s mĩĩĩ sàỉỉỉ kho o@1 :-)-)` | EvidRobust pred=0 [('b*c*s', 0.002), ('mĩĩĩ', 0.002), ('sàỉỉỉ', 0.002), ('Mu@', 0.001), ('k/h/õ', 0.001)] | Standard pred=2 [('hop', 0.912), ('mĩĩĩ', 0.831), ('emmm', 0.395), ('b*c*s', 0.375), ('sàỉỉỉ', 0.35)]
