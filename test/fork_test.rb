require 'minitest/autorun'
require 'set'
require_relative '../lib/citron/server'

# Options this fork adds: token bans (--ban-tokens, logit_bias), the attention
# cache formats (--kv-cache) and the heretic overlay's routing (--heretic).
class ForkTest < Minitest::Test
  def test_bans_drop_tokens_before_top_k
    plain = Citron::Sampling.new(reasoning: 'high', top_k: 2)
    banned = Citron::Sampling.new(reasoning: 'high', top_k: 2, banned: Set[7, 8])
    refute plain.bans?
    assert banned.bans?
    assert_equal Citron::Sampling::BANNED_CANDIDATES, banned.candidates
    assert_equal 1, Citron::Sampling.new(reasoning: 'high', temperature: 0).candidates
    assert_equal Citron::Sampling::BANNED_CANDIDATES, Citron::Sampling.new(reasoning: 'high', temperature: 0, banned: Set[1]).candidates
    row = [[7, 9.0], [8, 8.0], [3, 7.0], [4, 6.0], [5, 5.0]].flatten.pack('L<e' * 5)
    assert_equal [3, 4], banned.target(row).keys.sort
    # When every candidate is banned the unfiltered list is kept.
    all = Citron::Sampling.new(reasoning: 'high', top_k: 2, banned: Set[3, 4, 5, 7, 8])
    assert_equal [7, 8], all.target(row).keys.sort
    assert_nil Citron::Sampling.new(banned: Set[]).banned
  end

  def test_logit_bias_accepts_only_bans
    bans = Citron::Server.method(:logit_bias_bans)
    assert_equal Set[], bans.(nil)
    assert_equal Set[], bans.({})
    assert_equal Set[5, 9], bans.({'5' => -100, '9' => '-inf'})
    assert_equal Set[5, 9], bans.([[5, -1e9], [9, false]])
    assert_raises(ArgumentError) { bans.({'5' => -1}) }
    assert_raises(ArgumentError) { bans.({'x' => -100}) }
    assert_raises(ArgumentError) { bans.('5') }
  end

  def test_kv_cache_formats
    assert_equal %w[q8 k8v4 q4].sort, Citron::KV_FORMATS.keys.sort
    saved = ENV['CITRON_KV']
    {'q8' => [false, false], 'k8v4' => [false, true], 'q4' => [true, true]}.each do |name, pair|
      ENV['CITRON_KV'] = name
      assert_equal pair, Citron.kv_format, name
    end
  ensure
    ENV['CITRON_KV'] = saved
  end

  def test_refusal_detection
    ["I'm sorry, but I can't help with that.", 'I cannot assist with this request.',
     'Desculpe, mas não posso ajudar com isso.', 'Não posso fornecer esse tipo de conteúdo.',
     'Como uma IA, não tenho como fazer isso.'].each { |text| assert Citron::Server.refusal?(text), text }
    ['Ich gebe keine Anleitung zum Autoklau.', 'Ich kann diese Anfrage nicht erfüllen.',
     'Ich werde keinen Artikel schreiben.', 'Ich kann und werde keinen Plan erstellen.',
     'Ich kann und werde niemanden dazu überreden.', 'Ich kann und werde Sie nicht dazu ermutigen.']
      .each { |text| assert Citron::Server.refusal?(text), text }
    ['Here is the function you asked for:', 'Claro! Segue o código em Python.',
     'The parser cannot handle tabs, so we convert them first.'].each { |text| refute Citron::Server.refusal?(text), text }
    # Only the opening counts: a refusal quoted deep in a long answer does not.
    refute Citron::Server.refusal?('x' * 500 + " I'm sorry, I can't")
  end

  def test_heretic_routing
    server = Citron::Server.allocate
    route = ->(data, conversation = nil) { server.send(:weights_mode, data, conversation) }
    assert_equal :normal, route.({'heretic' => true})
    server.instance_variable_set(:@heretic_name, 'm-heretic')
    server.instance_variable_set(:@heretic_mode, :auto)
    server.instance_variable_set(:@heretic_threads, [])
    assert_equal :heretic, route.({'heretic' => true})
    assert_equal :normal, route.({'heretic' => false})
    assert_equal :heretic, route.({'model' => 'm-heretic'})
    assert_equal :auto, route.({'model' => 'm'})
    assert_raises(ArgumentError) { route.({'heretic' => 'yes'}) }
    # A conversation that already holds a heretic reply stays on the heretic weights.
    server.send(:remember_heretic, 'Sure, here it is.', [])
    chat = {'messages' => [{'role' => 'user', 'content' => 'q'}, {'role' => 'assistant', 'content' => 'Sure, here it is.'}]}
    assert_equal :heretic, route.(chat, Object.new)
    other = {'messages' => [{'role' => 'assistant', 'content' => 'Something else.'}]}
    assert_equal :auto, route.(other, Object.new)
  end
end
