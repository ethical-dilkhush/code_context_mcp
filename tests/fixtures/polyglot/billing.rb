require 'json'
require_relative 'tax'

module Billing
  # Computes invoices.
  class Invoice < Document
    def initialize(items)
      @items = items
    end

    def total
      subtotal + Tax.compute(subtotal)
    end

    def self.parse(text)
      new(JSON.parse(text))
    end
  end

  def self.helper
    format_money(1)
  end
end
