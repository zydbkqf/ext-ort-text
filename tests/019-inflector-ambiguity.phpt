--TEST--
Inflector: ambiguous inflections keep the expected rule-derived lemma
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!file_exists(__DIR__ . '/fixtures/paradigm.bin')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Text\Inflector;

$i = new Inflector();
$i->load(['language' => 'en', 'paradigm' => __DIR__ . '/fixtures/paradigm.bin']);

function lemmas(Inflector $inflector, string $word): array {
    $out = [];
    foreach ($inflector->analyze($word) as $token) {
        foreach ($token['analyses'] as $analysis) {
            $out[$analysis['lemma']] = true;
        }
    }
    return array_keys($out);
}

$cases = [
    'using'    => ['use'],
    'axes'     => ['ax', 'axe'],
    'lying'    => ['lie'],
    'tried'    => ['try'],
    'stopped'  => ['stop'],
    'houses'   => ['house'],
];
foreach ($cases as $word => $expected) {
    $got = lemmas($i, $word);
    foreach ($expected as $need) {
        echo $word, ' ', $need, ': ', in_array($need, $got) ? 'yes' : 'NO', "\n";
    }
}
?>
--EXPECT--
using use: yes
axes ax: yes
axes axe: yes
lying lie: yes
tried try: yes
stopped stop: yes
houses house: yes
