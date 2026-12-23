--TEST--
Rewriter (gec-t5-small int8) real fixture: encoder-decoder greedy GEC rewrite, eos/maxNewTokens stop, the trailing-ellipsis guard and a round-trip consistency check. The engine takes two core Sessions (encoder + decoder) and the artifact tokenizer. SKIP if the weights are absent.
--SKIPIF--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!rm_assets_present('rewriter_gec_t5')) die('skip Rewriter model fixture missing');
?>
--FILE--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\Rewriter;

$assets = rm_verify('rewriter_gec_t5');
foreach (['encoder', 'decoder', 'config', 'tokenizer'] as $role) {
    if (!isset($assets[$role])) {
        echo "missing role=$role\n";
        exit(1);
    }
}

$config = json_decode(file_get_contents($assets['config']), true);
$contractOk = ($config['vocab_size'] ?? 0) === 32128 &&
    ($config['eos_token_id'] ?? -1) === 1 &&
    ($config['decoder_start_token_id'] ?? -1) === 0 &&
    ($config['pad_token_id'] ?? -1) === 0;

$tok = new Tokenizer();
$tok->load(['tokenizer' => $assets['tokenizer']]);

$rewriter = new Rewriter();
$rewriter->load([
    'model' => $assets['encoder'],
    'encoder' => new Session($assets['encoder']),
    'decoder' => new Session($assets['decoder']),
    'tokenizer' => $tok,
    'specialTokens' => ['decoderStart' => 0, 'eos' => 1, 'pad' => 0],
    'vocabSize' => 32128,
    'maxSequenceLength' => 512,
    'maxNewTokens' => 64,
]);

// (input, accepted rewrite). A half-decoded budget cut or an untokenizable
// decode would fall back to the source and report truncated/decodeFailed.
$cases = [
    ['She go to school every day .', 'She goes to school every day.'],
    ['I has a apple .', 'I have an apple.'],
];

$legalGuards = ['none', 'trailing-ellipsis'];
$allOk = true;
$repeatOk = true;
$flagsOk = true;
$guardOk = true;

foreach ($cases as [$source, $golden]) {
    $run = fn() => $rewriter->rewrite($source);
    $result = $run();
    $repeat = $run();

    if ($result['text'] !== $golden) $allOk = false;
    if ($result['truncated'] || $result['decodeFailed']) $flagsOk = false;
    if (!in_array($result['guard'], $legalGuards, true)) $guardOk = false;
    if ($repeat['text'] !== $result['text'] ||
        $repeat['truncated'] !== $result['truncated'] ||
        $repeat['decodeFailed'] !== $result['decodeFailed'] ||
        $repeat['guard'] !== $result['guard']) {
        $repeatOk = false;
    }
    echo 'rewrite=', $result['text'], "\n";
    echo 'flags=', (!$result['truncated'] && !$result['decodeFailed'] ? 'ok' : 'bad'),
        ' guard=', $result['guard'], "\n";
}

// Memory budget: a sub-byte cap rejects the run before the first decode step,
// before any half-decoded string is produced.
$budgetRewriter = new Rewriter();
$budgetRewriter->load([
    'model' => $assets['encoder'],
    'encoder' => new Session($assets['encoder']),
    'decoder' => new Session($assets['decoder']),
    'tokenizer' => $tok,
    'specialTokens' => ['decoderStart' => 0, 'eos' => 1, 'pad' => 0],
    'vocabSize' => 32128,
    'maxSequenceLength' => 512,
    'maxNewTokens' => 64,
    'memoryBudgetBytes' => 1,
]);
$budgetOk = false;
try {
    $budgetRewriter->rewrite('She go to school every day .');
} catch (\OnnxRuntime\Text\TextException $t) {
    $budgetOk = explode(':', $t->getMessage())[0] === 'MEMORY_LIMIT_EXCEEDED';
}

echo 'contract=', $contractOk ? 'yes' : 'no', "\n";
echo 'golden=', $allOk ? 'yes' : 'no', "\n";
echo 'flags=', $flagsOk ? 'ok' : 'bad', "\n";
echo 'guard=', $guardOk ? 'ok' : 'bad', "\n";
echo 'repeat=', $repeatOk ? 'ok' : 'bad', "\n";
echo 'budget=', $budgetOk ? 'ok' : 'bad', "\n";
?>
--EXPECT--
rewrite=She goes to school every day.
flags=ok guard=none
rewrite=I have an apple.
flags=ok guard=none
contract=yes
golden=yes
flags=ok
guard=ok
repeat=ok
budget=ok
