using System.Collections.Generic;
using Shop.Models;

namespace Shop.Services
{
    /// <summary>Handles orders.</summary>
    public class OrderService : ServiceBase, IOrderService
    {
        public int Count { get; set; }

        public OrderService(IRepo repo)
        {
            _repo = repo;
        }

        public Order Place(Cart cart)
        {
            Validate(cart);
            return _repo.Save(new Order(cart));
        }

        public int Total() => Count * 2;
    }

    public interface IOrderService
    {
        Order Place(Cart cart);
    }

    public record Money(decimal Amount);

    public enum Status { Open, Closed }
}
