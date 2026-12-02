package shop.cart

import shop.model.Item
import shop.util.Money as M

/** A shopping cart. */
class Cart(val owner: String) : Base(), Sized {
    private val items = mutableListOf<Item>()

    fun add(item: Item): Int {
        validate(item)
        items.add(item)
        return items.size
    }

    fun total() = items.sumOf { it.price }

    companion object {
        fun empty(): Cart = Cart("nobody")
    }
}

interface Sized {
    fun size(): Int
}

object Registry {
    fun lookup(id: String): Cart? = null
}

enum class Tier { FREE, PAID }

fun checkout(cart: Cart): Boolean {
    return pay(cart.total())
}
