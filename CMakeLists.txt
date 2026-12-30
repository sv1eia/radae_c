#-----------------------------------------------------------------------------
# radae_c - pure-C port of the RADE V1 modem.
#
# Linux/macOS + CMake(VS2026) build. The deterministic DSP core builds with only
# a C compiler + libm (RADC_WITH_OPUS=OFF). The full neural codec additionally
# needs the Opus DNN engine and the generated weight arrays (RADC_WITH_OPUS=ON);
# see RADEV1_to_C_implementation_plan.md Part B / cmake/BuildOpus.cmake.
#-----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.16)
project(radae_c C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(RADC_WITH_OPUS "Build the neural encoder/decoder + vocoder (needs Opus DNN + weights)" OFF)
option(RADC_SANITIZE_THREAD "Build with ThreadSanitizer (Linux/Clang/GCC) for the concurrency gate" OFF)

# ThreadSanitizer applies to all radae_c targets (not the prebuilt Opus). Set
# before any target so the whole library + tests are instrumented.
if(RADC_SANITIZE_THREAD)
  add_compile_options(-fsanitize=thread -g -O1)
  add_link_options(-fsanitize=thread)
endif()

# Deterministic DSP / modem core - no third-party deps beyond libm.
set(RADC_DSP_SRC
    src/radc_modem.c
    src/radc_bpf.c
    src/radc_mod.c
    src/radc_demod.c
    src/radc_acq.c)

add_library(radc_dsp STATIC ${RADC_DSP_SRC})
target_include_directories(radc_dsp PUBLIC src)
target_link_libraries(radc_dsp PUBLIC m)


# Neural codec + tests (require Opus DNN; off by default).
#
# Provide a prebuilt Opus via -DOPUS_DIR=<opus source root> -DOPUS_LIB=<libopus.a>
# (this is how both targets work: Linux/WSL2 dev points at a locally built tree;
# Windows/Thetis links the vendored opus_dnn via the MSVC .vcxproj, not CMake).
# If OPUS_DIR is not given, fall back to the autotools fetch in BuildOpus.cmake.
if(RADC_WITH_OPUS)
  set(OPUS_DIR "" CACHE PATH "Opus DNN source root (has dnn/ celt/ include/ silk/)")
  set(OPUS_LIB "" CACHE FILEPATH "Prebuilt libopus static library")

  set(RADC_NN_SRC
      src/radc_enc.c src/radc_dec.c
      src/rade_enc_data.c src/rade_dec_data.c
      src/radc_enc_v2.c src/rade_enc_v2_data.c
      src/radc_dec_v2.c src/rade_dec_v2_data.c
      src/radc_sync_v2.c src/rade_sync_data.c
      src/radc_modem_v2.c src/radc_mod_v2.c src/radc_tx_v2.c
      src/radc_acq_v2.c src/radc_demod_v2.c src/radc_rx_v2.c)

  add_library(radc_nn STATIC ${RADC_NN_SRC})
  target_include_directories(radc_nn PUBLIC src)
  target_compile_definitions(radc_nn PRIVATE IS_BUILDING_RADE_API=1 RADE_PYTHON_FREE=1)

  if(OPUS_DIR AND OPUS_LIB)
    target_include_directories(radc_nn PUBLIC
        ${OPUS_DIR}/dnn ${OPUS_DIR}/celt ${OPUS_DIR}/include ${OPUS_DIR}/silk)
    target_link_libraries(radc_nn PUBLIC ${OPUS_LIB} m)
  else()
    include(cmake/BuildOpus.cmake)
    target_link_libraries(radc_nn PUBLIC opus m)
  endif()

  add_executable(test_enc_dec test/test_enc_dec.c)
  target_link_libraries(test_enc_dec radc_nn)
  add_test(NAME enc_dec_smoke COMMAND test_enc_dec)

  add_executable(test_enc_parity test/test_enc_parity.c)
  target_link_libraries(test_enc_parity radc_nn)
  add_test(NAME enc_parity COMMAND test_enc_parity
           ${CMAKE_SOURCE_DIR}/test/ref/parity_feats.f32
           ${CMAKE_SOURCE_DIR}/test/ref/parity_z.f32)

  # RADE V2 encoder graph. Parity vs the Python stateful V2 encoder
  # (tools/dump_enc_v2_parity.py, n() disabled), golden in test/ref/v2.
  add_executable(test_enc_v2_parity test/test_enc_v2_parity.c)
  target_link_libraries(test_enc_v2_parity radc_nn)
  add_test(NAME enc_v2_parity COMMAND test_enc_v2_parity
           ${CMAKE_SOURCE_DIR}/test/ref/v2/enc_v2_feats.f32
           ${CMAKE_SOURCE_DIR}/test/ref/v2/enc_v2_z.f32)

  # RADE V2 decoder graph. Parity vs the Python stateful V2 decoder.
  add_executable(test_dec_v2_parity test/test_dec_v2_parity.c)
  target_link_libraries(test_dec_v2_parity radc_nn)
  add_test(NAME dec_v2_parity COMMAND test_dec_v2_parity
           ${CMAKE_SOURCE_DIR}/test/ref/v2/dec_v2_z.f32
           ${CMAKE_SOURCE_DIR}/test/ref/v2/dec_v2_feats.f32)

  # RADE V2 ML frame-sync net. Parity vs the Python FrameSyncNet.
  add_executable(test_sync_v2_parity test/test_sync_v2_parity.c)
  target_link_libraries(test_sync_v2_parity radc_nn)
  add_test(NAME sync_v2_parity COMMAND test_sync_v2_parity
           ${CMAKE_SOURCE_DIR}/test/ref/v2/dec_v2_z.f32
           ${CMAKE_SOURCE_DIR}/test/ref/v2/sync_v2_prob.f32)

  # RADE V2 transmitter: modulator isolation + full TX + EOO, vs
  # RADEv2Transmitter (tools/dump_tx_v2.py).
  add_executable(test_tx_v2_parity test/test_tx_v2_parity.c)
  target_link_libraries(test_tx_v2_parity radc)   # radc (full lib) - radc_tx_v2 uses radc_bpf
  add_test(NAME tx_v2_parity COMMAND test_tx_v2_parity ${CMAKE_SOURCE_DIR}/test/ref/v2)

  # RADE V2 receiver state machine: state trace + decoded latents vs
  # rx2.py (test/ref/v2/rx_v2_state.i16, rx_v2_zhat.f32).
  add_executable(test_rx_v2 test/test_rx_v2.c)
  target_link_libraries(test_rx_v2 radc)   # radc (full lib) - radc_rx_v2 now uses radc_bpf
  add_test(NAME rx_v2 COMMAND test_rx_v2 ${CMAKE_SOURCE_DIR}/test/ref/v2)

  # Full library (DSP + neural codec + pipelines + public API) and end-to-end test.
  add_library(radc STATIC
      ${RADC_DSP_SRC} ${RADC_NN_SRC}
      src/radc_tx.c src/radc_rx.c src/radc_api.c)
  target_include_directories(radc PUBLIC src)
  target_compile_definitions(radc PRIVATE IS_BUILDING_RADE_API=1 RADE_PYTHON_FREE=1)
  if(OPUS_DIR AND OPUS_LIB)
    target_include_directories(radc PUBLIC
        ${OPUS_DIR}/dnn ${OPUS_DIR}/celt ${OPUS_DIR}/include ${OPUS_DIR}/silk)
    target_link_libraries(radc PUBLIC ${OPUS_LIB} m)
  else()
    target_link_libraries(radc PUBLIC opus m)
  endif()

  add_executable(test_loopback test/test_loopback.c)
  target_link_libraries(test_loopback radc)
  add_test(NAME loopback COMMAND test_loopback)

  # Minimal public-API exerciser: V1/V2 selection + V2 E2E.
  add_executable(rade_exerciser tools/rade_exerciser.c)
  target_link_libraries(rade_exerciser radc)

  # V2 TX/RX file CLIs (public API) for channel-robustness testing + the binary
  # names the upstream radae ctests expect.
  add_executable(radae_v2_tx tools/radae_v2_tx.c)
  target_link_libraries(radae_v2_tx radc)
  add_executable(radae_v2_rx tools/radae_v2_rx.c)
  target_link_libraries(radae_v2_rx radc)

  # V2 ctests: protocol selection + V2 public-API end-to-end loopback.
  add_executable(test_select_v2 test/test_select_v2.c)
  target_link_libraries(test_select_v2 radc)
  add_test(NAME select_v2 COMMAND test_select_v2)

  add_executable(test_loopback_v2 test/test_loopback_v2.c)
  target_link_libraries(test_loopback_v2 radc)
  add_test(NAME loopback_v2 COMMAND test_loopback_v2)

  # V2 BPSK aux data-symbol channel: cycle a text bitstream through the public
  # data-symbol API and recover it from the Rx soft decisions.
  add_executable(test_data_symbol_v2 test/test_data_symbol_v2.c)
  target_link_libraries(test_data_symbol_v2 radc)
  add_test(NAME data_symbol_v2 COMMAND test_data_symbol_v2)

  # V2 receiver protections: wrong-carrier veto and tuning direction, non-finite
  # input guard, sample clock drift tracking.
  add_executable(test_rx_protect_v2 test/test_rx_protect_v2.c)
  target_link_libraries(test_rx_protect_v2 radc)
  foreach(case tune nonfinite drift)
    add_test(NAME rx_protect_v2_${case} COMMAND test_rx_protect_v2 ${case}
             ${CMAKE_SOURCE_DIR}/test/ref/v2/tx_v2_feats.f32)
  endforeach()

  # Concurrency/re-entrancy gate: V1+V2 streams on parallel threads, each
  # bit-identical to its single-thread run. Build with -DRADC_SANITIZE_THREAD=ON
  # for the ThreadSanitizer race-detection variant.
  find_package(Threads REQUIRED)
  add_executable(test_concurrency_v2 test/test_concurrency_v2.c)
  target_link_libraries(test_concurrency_v2 radc Threads::Threads)
  add_test(NAME concurrency_v2 COMMAND test_concurrency_v2)
endif()

enable_testing()

add_executable(test_modem_roundtrip test/test_modem_roundtrip.c)
target_link_libraries(test_modem_roundtrip radc_dsp m)
add_test(NAME modem_roundtrip COMMAND test_modem_roundtrip)

add_executable(diff_f32 test/diff_f32.c)
target_link_libraries(diff_f32 m)

# RADE V2 modem geometry - DSP only, no Opus. Parity vs Python golden
# vectors generated by tools/dump_modem_v2.py (test/ref/v2).
add_executable(test_modem_v2 test/test_modem_v2.c src/radc_modem_v2.c)
target_include_directories(test_modem_v2 PRIVATE src)
target_link_libraries(test_modem_v2 m)
add_test(NAME modem_v2_parity COMMAND test_modem_v2 ${CMAKE_SOURCE_DIR}/test/ref/v2)

# RADE V2 acquisition - DSP only, no Opus. CP-autocorr timing/SNR
# parity vs rx2.py traces (test/ref/v2/acq_v2_*).
add_executable(test_acq_v2_parity test/test_acq_v2_parity.c src/radc_acq_v2.c src/radc_modem_v2.c)
target_include_directories(test_acq_v2_parity PRIVATE src)
target_link_libraries(test_acq_v2_parity m)
add_test(NAME acq_v2_parity COMMAND test_acq_v2_parity ${CMAKE_SOURCE_DIR}/test/ref/v2)

# RADE V2 demodulator + EOO detector - DSP only, no Opus. Parity vs
# model.receiver / _detect_eoo (test/ref/v2/demod_v2_*, eoo_v2_*).
add_executable(test_demod_v2_parity test/test_demod_v2_parity.c src/radc_demod_v2.c src/radc_modem_v2.c)
target_include_directories(test_demod_v2_parity PRIVATE src)
target_link_libraries(test_demod_v2_parity m)
add_test(NAME demod_v2_parity COMMAND test_demod_v2_parity ${CMAKE_SOURCE_DIR}/test/ref/v2)
