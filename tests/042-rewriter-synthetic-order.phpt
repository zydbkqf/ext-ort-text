--TEST--
Rewriter synthetic graphs: name-based input slot resolution and name-based output binding under swapped input/output order, plus budget-cut fallback and invalid-logits rejection. Weight-free round-trip fixtures; no trained weights required. SKIP if the fixtures or core are absent.
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
$fixtures = __DIR__ . '/fixtures';
foreach (['rw_encoder.onnx', 'rw_encoder_swap_inputs.onnx', 'rw_decoder.onnx',
          'rw_decoder_swap_inputs.onnx', 'rw_decoder_swap_outputs.onnx',
          'rw_decoder_non_eos.onnx', 'rw_decoder_nan.onnx',
          'rw_decoder_wrong_width.onnx'] as $f) {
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

function loadRewriter($tok, $enc, $dec, $maxNew = 4) {
    $r = new Rewriter();
    $r->load([
        'model' => $enc,
        'encoder' => new Session($enc),
        'decoder' => new Session($dec),
        'tokenizer' => $tok,
        'specialTokens' => ['decoderStart' => 0, 'eos' => 1, 'pad' => 0],
        'vocabSize' => 4,
        'maxSequenceLength' => 128,
        'maxNewTokens' => $maxNew,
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

// A whitespace-only source (ASCII or Unicode separator) is rejected before
// any encoder/decoder run: NBSP, EM SPACE, IDEOGRAPHIC SPACE and NEL.
$blankCases = ["   \t\n\r", "\u{00A0}", "\u{2003}", "\u{3000}", "\u{0085}"];
$blankOk = true;
foreach ($blankCases as $ws) {
    try {
        $baseline->rewrite($ws);
        $blankOk = false;
    } catch (\OnnxRuntime\Text\TextException $t) {
        if (explode(':', $t->getMessage())[0] !== 'EMPTY_TEXT') $blankOk = false;
    }
}

// Budget cut: a non-eos token wins every step and the one-token budget runs
// out, so the source is returned verbatim with `truncated` set.
$budget = loadRewriter($tok, "$fixtures/rw_encoder.onnx",
                       "$fixtures/rw_decoder_non_eos.onnx", 1);
$cut = $budget->rewrite('hello world');
$cutOk = hasResultShape($cut) && $cut['text'] === 'hello world' &&
    $cut['truncated'] && !$cut['decodeFailed'] && $cut['guard'] === 'none';

// Non-finite logits and a width that disagrees with the declared vocabulary
// are rejected through the PHP API as contract mismatches.
$nanOk = false;
try {
    loadRewriter($tok, "$fixtures/rw_encoder.onnx", "$fixtures/rw_decoder_nan.onnx")
        ->rewrite('hello world');
} catch (\OnnxRuntime\Text\TextException $t) {
    $nanOk = explode(':', $t->getMessage())[0] === 'MODEL_CONTRACT_MISMATCH';
}

$widthOk = false;
try {
    loadRewriter($tok, "$fixtures/rw_encoder.onnx",
                 "$fixtures/rw_decoder_wrong_width.onnx")->rewrite('hello world');
} catch (\OnnxRuntime\Text\TextException $t) {
    $widthOk = explode(':', $t->getMessage())[0] === 'MODEL_CONTRACT_MISMATCH';
}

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
echo 'blank=', $blankOk ? 'ok' : 'bad', "\n";
echo 'budgetCut=', $cutOk ? 'ok' : 'bad', "\n";
echo 'nan=', $nanOk ? 'ok' : 'bad', "\n";
echo 'width=', $widthOk ? 'ok' : 'bad', "\n";
?>
--EXPECT--
baseline=ok
swapInput=ok
swapOutput=ok
blank=ok
budgetCut=ok
nan=ok
width=ok
