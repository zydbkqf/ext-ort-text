--TEST--
Rewriter synthetic graphs: name-based input slot resolution and name-based output binding under swapped input/output order. Weight-free round-trip fixtures; no trained weights required. SKIP if the fixtures or core are absent.
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
$fixtures = __DIR__ . '/fixtures';
foreach (['rw_encoder.onnx', 'rw_encoder_swap_inputs.onnx', 'rw_decoder.onnx',
          'rw_decoder_swap_inputs.onnx', 'rw_decoder_swap_outputs.onnx'] as $f) {
    if (!file_exists("$fixtures/$f")) die('skip fixture missing');
}
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\Rewriter;

$fixtures = __DIR__ . '/fixtures';
$tok = new Tokenizer();
$tok->load(['tokenizer' => "$fixtures/tiny_bpe_tokenizer.json"]);

function loadRewriter($tok, $enc, $dec) {
    $r = new Rewriter();
    $r->load([
        'model' => $enc,
        'encoder' => new Session($enc),
        'decoder' => new Session($dec),
        'tokenizer' => $tok,
        'specialTokens' => ['decoderStart' => 0, 'eos' => 1, 'pad' => 0],
        'vocabSize' => 4,
        'maxSequenceLength' => 128,
        'maxNewTokens' => 4,
        'outputs' => ['encoderHidden' => 'encoder_hidden_states', 'decoderLogits' => 'logits'],
    ]);
    return $r;
}

function hasResultShape($r) {
    return is_array($r) && array_key_exists('text', $r) &&
        array_key_exists('truncated', $r) && array_key_exists('decodeFailed', $r) &&
        array_key_exists('guard', $r);
}

// Baseline: graphs declare their inputs in the conventional order. The decoder
// logits keep eos on the first step, so there are no generated tokens and the
// result is an empty admitted text.
$baseline = loadRewriter($tok, "$fixtures/rw_encoder.onnx", "$fixtures/rw_decoder.onnx");
$base = $baseline->rewrite('hello world');

// Swapped inputs: the encoder declares [attention_mask, input_ids] and the
// decoder [encoder_hidden_states, decoder_input_ids]. Slot resolution is by
// name, so the run must match the baseline instead of feeding positionally.
$swapIn = loadRewriter($tok, "$fixtures/rw_encoder_swap_inputs.onnx",
                       "$fixtures/rw_decoder_swap_inputs.onnx");
$swapped = $swapIn->rewrite('hello world');

// Swapped outputs: an auxiliary tensor precedes `logits`. The decoder must
// bind by name; picking the first output would read the [1,1,1] auxiliary and
// fail the vocab dimension check instead of returning a row.
$swapOut = loadRewriter($tok, "$fixtures/rw_encoder.onnx",
                         "$fixtures/rw_decoder_swap_outputs.onnx");
$swappedOut = $swapOut->rewrite('hello world');

$baselineOk = hasResultShape($base) && $base['text'] === '' &&
    !$base['truncated'] && !$base['decodeFailed'] && $base['guard'] === 'none';
$swapInputOk = hasResultShape($swapped) && $swapped['text'] === $base['text'] &&
    $swapped['truncated'] === $base['truncated'] &&
    $swapped['decodeFailed'] === $base['decodeFailed'] &&
    $swapped['guard'] === $base['guard'];
$swapOutputOk = hasResultShape($swappedOut) && $swappedOut['text'] === $base['text'] &&
    !$swappedOut['truncated'] && !$swappedOut['decodeFailed'] &&
    $swappedOut['guard'] === 'none';

echo 'baseline=', $baselineOk ? 'ok' : 'bad', "\n";
echo 'swapInput=', $swapInputOk ? 'ok' : 'bad', "\n";
echo 'swapOutput=', $swapOutputOk ? 'ok' : 'bad', "\n";
?>
--EXPECT--
baseline=ok
swapInput=ok
swapOutput=ok
